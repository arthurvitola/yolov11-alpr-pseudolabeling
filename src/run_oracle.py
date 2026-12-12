import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO


# ================= CONFIGURATION =================
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "rodosol_alpr"
DEFAULT_SPLITS_CSV = REPO_ROOT / "splits" / "dataset_splits_3fold.csv"
DEFAULT_WORK_DIR = REPO_ROOT / "workspace"

INIT_SIZE = 16000  # Full training set (Oracle / Upper Bound)
K_FOLDS = 3
EPOCHS = 20
PATIENCE = 4
BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fully Supervised Oracle Baseline (YOLOv11n)"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the RodoSol-ALPR dataset root directory",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=DEFAULT_SPLITS_CSV,
        help="Path to the deterministic 3-fold splits CSV file",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Output directory for experiment runs and logs",
    )
    return parser.parse_args()


def setup_yaml(yaml_path: str, train_dir: str, val_dir: str) -> None:
    """Creates the YAML configuration file for the YOLO dataset."""
    data = {
        "train": train_dir,
        "val": val_dir,
        "nc": 4,
        "names": [
            "cars-me",
            "cars-br",
            "motorcycle-me",
            "motorcycle-br",
        ],
    }

    with open(yaml_path, "w", encoding="utf-8") as file:
        yaml.dump(data, file, default_flow_style=False)


def export_subset(
    df_subset: pd.DataFrame,
    dest_images: str,
    dest_labels: str,
) -> None:
    """Exports a dataset subset using hard links or file copies."""
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)

    for _, row in df_subset.iterrows():
        image_source = row["image_path"]
        image_name = os.path.basename(image_source)
        dest_image_path = os.path.join(dest_images, image_name)

        if not os.path.exists(dest_image_path):
            try:
                os.link(image_source, dest_image_path)
            except OSError:
                shutil.copy2(image_source, dest_image_path)

        label_name = (
            image_name.replace(".jpg", ".txt")
            .replace(".png", ".txt")
        )
        annotation = row["yolo_annotation"]

        with open(
            os.path.join(dest_labels, label_name),
            "w",
            encoding="utf-8",
        ) as file:
            file.write(str(annotation) + "\n")


def main() -> None:
    args = parse_args()

    exp_dir = os.path.join(str(args.work_dir), f"exp_init_{INIT_SIZE}")
    csv_exp_path = os.path.join(exp_dir, f"results_init_{INIT_SIZE}.csv")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n=======================================================")
    print("   STARTING ORACLE EXPERIMENT (100% SUPERVISED)")
    print(f"   Training Size: {INIT_SIZE} images | {K_FOLDS}-Fold CV")
    print("=======================================================\n")

    if not os.path.exists(csv_exp_path):
        df_init = pd.DataFrame(
            columns=[
                "initial_size",
                "fold",
                "round",
                "train_size",
                "unlabeled_left",
                "mAP@50",
                "mAP@50-95",
            ]
        )
        df_init.to_csv(csv_exp_path, index=False)

    df_all = pd.read_csv(args.splits)
    df_all["image_path"] = df_all["relative_image_path"].apply(
        lambda rel: str(args.data_root / rel)
    )

    for fold in range(K_FOLDS):
        print(f"\n>>> EXECUTING FOLD {fold}/{K_FOLDS - 1} (100% SUPERVISED) <<<")

        fold_dir = os.path.join(exp_dir, f"fold_{fold}")
        df_val = df_all[df_all["fold"] == fold].copy()
        df_train = df_all[df_all["fold"] != fold].copy()

        # Temporary validation directories
        temp_val_dir = os.path.join(fold_dir, "temp_val")
        val_img_dir = os.path.join(temp_val_dir, "images")
        val_lbl_dir = os.path.join(temp_val_dir, "labels")
        export_subset(df_val, val_img_dir, val_lbl_dir)

        # Temporary training directories
        round_dir = os.path.join(fold_dir, "round_0")
        temp_train_dir = os.path.join(round_dir, "temp_train")
        train_img_dir = os.path.join(temp_train_dir, "images")
        train_lbl_dir = os.path.join(temp_train_dir, "labels")
        yaml_path = os.path.join(round_dir, "dataset.yaml")

        export_subset(df_train, train_img_dir, train_lbl_dir)
        setup_yaml(yaml_path, train_img_dir, val_img_dir)

        # Model training
        model = YOLO("yolo11n.pt")
        model.train(
            data=yaml_path,
            epochs=EPOCHS,
            patience=PATIENCE,
            imgsz=640,
            batch=BATCH_SIZE,
            device=0,
            workers=2,
            project=round_dir,
            name="train_run",
            verbose=False,
        )

        # Evaluation on the held-out validation fold
        best_weights = os.path.join(
            round_dir, "train_run", "weights", "best.pt"
        )
        trained_model = YOLO(best_weights)
        metrics = trained_model.val(verbose=False)

        new_row = pd.DataFrame(
            [
                {
                    "initial_size": INIT_SIZE,
                    "fold": fold,
                    "round": 0,
                    "train_size": len(df_train),
                    "unlabeled_left": 0,
                    "mAP@50": metrics.box.map50,
                    "mAP@50-95": metrics.box.map,
                }
            ]
        )
        new_row.to_csv(csv_exp_path, mode="a", header=False, index=False)

        print(
            f"[OK] Fold {fold} completed | mAP@50-95: {metrics.box.map:.4f}"
        )

        if os.path.exists(temp_train_dir):
            shutil.rmtree(temp_train_dir)
        if os.path.exists(temp_val_dir):
            shutil.rmtree(temp_val_dir)

    print(
        f"\n[SUCCESS] Oracle experiment completed and saved to: {csv_exp_path}"
    )


if __name__ == "__main__":
    main()
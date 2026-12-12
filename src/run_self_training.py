import argparse
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import psutil
import yaml
from ultralytics import YOLO


# ================= SYSTEM RESOURCE RESTRICTIONS =================
try:
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception as error:
    print(f"[WARNING] Could not change process priority: {error}")


# ================= GENERAL CONFIGURATION =================
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "rodosol_alpr"
DEFAULT_SPLITS_CSV = REPO_ROOT / "splits" / "dataset_splits_3fold.csv"
DEFAULT_WORK_DIR = REPO_ROOT / "workspace"

EXPERIMENT_SIZES = [500, 1000, 2000, 4000, 8000]
K_FOLDS = 3
MAX_ROUNDS = 3
CONF_THRESHOLD = 0.90
EPOCHS_PER_ROUND = 20
BATCH_SIZE = 8
RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iterative Pseudo-Labeling on YOLOv11n for ALPR"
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
    write_pseudo: bool = False,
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

        annotation = (
            row["pseudo_label"]
            if write_pseudo and pd.notna(row.get("pseudo_label"))
            else row["yolo_annotation"]
        )

        with open(
            os.path.join(dest_labels, label_name),
            "w",
            encoding="utf-8",
        ) as file:
            file.write(str(annotation) + "\n")


def run_single_experiment(
    initial_size: int,
    df_all: pd.DataFrame,
    base_work_dir: str,
) -> pd.DataFrame:
    """Executes a single experiment across all cross-validation folds."""
    print("\n=======================================================")
    print(f"   STARTING EXPERIMENT: INITIAL_TRAIN_SIZE = {initial_size}")
    print("=======================================================\n")

    exp_dir = os.path.join(base_work_dir, f"exp_init_{initial_size}")
    os.makedirs(exp_dir, exist_ok=True)

    csv_exp_path = os.path.join(exp_dir, f"results_init_{initial_size}.csv")
    results_log = []

    start_time = time.time()
    rounds_executed = 0

    for fold in range(K_FOLDS):
        print(f"\n>>>> [INIT {initial_size}] FOLD {fold + 1}/{K_FOLDS} <<<<")

        df_val = df_all[df_all["fold"] == fold].copy()
        df_train_pool = (
            df_all[df_all["fold"] != fold]
            .sample(frac=1, random_state=RANDOM_SEED)
            .reset_index(drop=True)
        )

        actual_init_size = min(initial_size, len(df_train_pool))
        labeled_pool = (
            df_train_pool.iloc[:actual_init_size].copy().reset_index(drop=True)
        )
        unlabeled_pool = (
            df_train_pool.iloc[actual_init_size:].copy().reset_index(drop=True)
        )
        unlabeled_pool["pseudo_label"] = None

        fold_dir = os.path.join(exp_dir, f"fold_{fold}")

        # Temporary validation directory structure
        temp_val_dir = os.path.join(fold_dir, "temp_val")
        val_img_dir = os.path.join(temp_val_dir, "images")
        val_lbl_dir = os.path.join(temp_val_dir, "labels")
        export_subset(df_val, val_img_dir, val_lbl_dir)

        for round_idx in range(MAX_ROUNDS):
            rounds_executed += 1

            print(
                f"\n--- [Init {initial_size}] Fold {fold} | Round {round_idx} | "
                f"Training: {len(labeled_pool)} images ---"
            )

            round_dir = os.path.join(fold_dir, f"round_{round_idx}")
            temp_train_dir = os.path.join(round_dir, "temp_train")
            train_img_dir = os.path.join(temp_train_dir, "images")
            train_lbl_dir = os.path.join(temp_train_dir, "labels")
            yaml_path = os.path.join(round_dir, "dataset.yaml")

            export_subset(
                labeled_pool,
                train_img_dir,
                train_lbl_dir,
                write_pseudo=True,
            )
            setup_yaml(yaml_path, train_img_dir, val_img_dir)

            # 1. Model training (re-initialized from COCO weights each round)
            model = YOLO("yolo11n.pt")
            model.train(
                data=yaml_path,
                epochs=EPOCHS_PER_ROUND,
                patience=4,
                imgsz=640,
                batch=BATCH_SIZE,
                device=0,
                workers=2,
                project=round_dir,
                name="train_run",
                verbose=False,
            )

            # 2. Evaluation on the held-out validation fold
            best_weights = os.path.join(
                round_dir, "train_run", "weights", "best.pt"
            )
            trained_model = YOLO(best_weights)
            metrics = trained_model.val(verbose=False)

            results_log.append(
                {
                    "initial_size": initial_size,
                    "fold": fold,
                    "round": round_idx,
                    "train_size": len(labeled_pool),
                    "unlabeled_left": len(unlabeled_pool),
                    "mAP@50": metrics.box.map50,
                    "mAP@50-95": metrics.box.map,
                }
            )
            pd.DataFrame(results_log).to_csv(csv_exp_path, index=False)

            # 3. Pseudo-label generation and confidence filtering
            if round_idx < MAX_ROUNDS - 1 and len(unlabeled_pool) > 0:
                print(
                    f"Generating pseudo-labels for {len(unlabeled_pool)} images..."
                )
                new_labels_count = 0
                indexes_to_move = []

                for idx, row in unlabeled_pool.iterrows():
                    results = trained_model.predict(
                        row["image_path"], verbose=False
                    )[0]
                    boxes = results.boxes

                    if len(boxes) > 0:
                        high_conf = boxes[boxes.conf >= CONF_THRESHOLD]
                        if len(high_conf) > 0:
                            pseudo_lines = [
                                (
                                    f"{int(box.cls[0].item())} "
                                    f"{box.xywhn[0][0]:.6f} "
                                    f"{box.xywhn[0][1]:.6f} "
                                    f"{box.xywhn[0][2]:.6f} "
                                    f"{box.xywhn[0][3]:.6f}"
                                )
                                for box in high_conf
                            ]
                            unlabeled_pool.at[idx, "pseudo_label"] = "\n".join(
                                pseudo_lines
                            )
                            indexes_to_move.append(idx)
                            new_labels_count += 1

                print(
                    f"Approved images (Conf >= {CONF_THRESHOLD}): {new_labels_count}"
                )

                if new_labels_count > 0:
                    approved_df = unlabeled_pool.loc[indexes_to_move].copy()
                    labeled_pool = pd.concat(
                        [labeled_pool, approved_df]
                    ).reset_index(drop=True)
                    unlabeled_pool = unlabeled_pool.drop(
                        indexes_to_move
                    ).reset_index(drop=True)

            # 4. Disk cleanup of temporary training images
            if os.path.exists(temp_train_dir):
                shutil.rmtree(temp_train_dir)

            elapsed = time.time() - start_time
            avg_round_time = elapsed / rounds_executed
            print(
                f"[Overall ETA Exp {initial_size}] "
                f"Elapsed: {elapsed / 3600:.2f}h | "
                f"Average per round: {avg_round_time / 60:.2f} min"
            )

        if os.path.exists(temp_val_dir):
            shutil.rmtree(temp_val_dir)

    return pd.DataFrame(results_log)


def consolidate_results(base_work_dir: str) -> None:
    """Consolidates experiment results into global and summary CSV files."""
    print("\n=======================================================")
    print("   CONSOLIDATING FINAL RESULTS FOR THE PAPER")
    print("=======================================================\n")

    all_dfs = []
    for size in EXPERIMENT_SIZES:
        csv_path = os.path.join(
            base_work_dir, f"exp_init_{size}", f"results_init_{size}.csv"
        )
        if os.path.exists(csv_path):
            all_dfs.append(pd.read_csv(csv_path))

    if not all_dfs:
        print("No results found for consolidation.")
        return

    df_global = pd.concat(all_dfs, ignore_index=True)
    df_global.to_csv(
        os.path.join(base_work_dir, "overall_raw_results.csv"), index=False
    )

    summary = (
        df_global.groupby(["initial_size", "round"])
        .agg(
            mean_train_size=("train_size", "mean"),
            mean_mAP50=("mAP@50", "mean"),
            std_mAP50=("mAP@50", "std"),
            mean_mAP50_95=("mAP@50-95", "mean"),
            std_mAP50_95=("mAP@50-95", "std"),
        )
        .reset_index()
    )

    summary["mAP@50 (Mean±SD)"] = summary.apply(
        lambda row: f"{row['mean_mAP50']:.4f} ± {row['std_mAP50']:.4f}",
        axis=1,
    )
    summary["mAP@50-95 (Mean±SD)"] = summary.apply(
        lambda row: f"{row['mean_mAP50_95']:.4f} ± {row['std_mAP50_95']:.4f}",
        axis=1,
    )

    summary_path = os.path.join(base_work_dir, "consolidated_paper_table.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Paper-ready table saved to: {summary_path}")


def main() -> None:
    args = parse_args()
    base_work_dir = str(args.work_dir)
    os.makedirs(base_work_dir, exist_ok=True)

    df_all = pd.read_csv(args.splits)
    df_all["image_path"] = df_all["relative_image_path"].apply(
        lambda rel: str(args.data_root / rel)
    )

    for size in EXPERIMENT_SIZES:
        run_single_experiment(size, df_all, base_work_dir)

    consolidate_results(base_work_dir)
    print("\nEXPERIMENT BATCH COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

import os
import shutil

import pandas as pd
import yaml
from ultralytics import YOLO


# ================= CONFIGURATION =================
METADATA_CSV = r"C:\artigos\cotb2027\dataset_yolo\dataset_metadata.csv"
BASE_WORK_DIR = r"C:\artigos\cotb2027\active_learning_workspace"

INIT_SIZE = 16000  # Full training set (Oracle / Upper Bound)
EPOCHS = 20
PATIENCE = 4
BATCH_SIZE = 8
CONF_THRESHOLD = 0.90

EXP_DIR = os.path.join(
    BASE_WORK_DIR,
    f"exp_init_{INIT_SIZE}"
)

CSV_EXP_PATH = os.path.join(
    EXP_DIR,
    f"results_init_{INIT_SIZE}.csv"
)


def setup_yaml(
    yaml_path: str,
    train_dir: str,
    val_dir: str
) -> None:
    """
    Creates the YAML configuration file for the YOLO dataset.

    Args:
        yaml_path: Destination path of the YAML configuration file.
        train_dir: Directory containing training images.
        val_dir: Directory containing validation images.
    """
    data = {
        "train": train_dir,
        "val": val_dir,
        "nc": 4,
        "names": [
            "cars-br",
            "cars-me",
            "motorcycles-br",
            "motorcycles-me"
        ]
    }

    with open(yaml_path, "w", encoding="utf-8") as file:
        yaml.dump(data, file, default_flow_style=False)


def export_subset(
    df_subset: pd.DataFrame,
    dest_images: str,
    dest_labels: str
) -> None:
    """
    Exports a dataset subset using hard links or file copies.

    Args:
        df_subset: DataFrame containing the selected dataset samples.
        dest_images: Destination directory for images.
        dest_labels: Destination directory for YOLO annotations.
    """
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)

    for _, row in df_subset.iterrows():
        image_source = row["image_path"]
        image_name = os.path.basename(image_source)

        dest_image_path = os.path.join(
            dest_images,
            image_name
        )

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
            encoding="utf-8"
        ) as file:
            file.write(str(annotation) + "\n")


def main() -> None:
    """
    Executes the fully supervised Oracle experiment using
    three-fold cross-validation.

    Args:
        None.
    """
    print("\n=======================================================")
    print("   STARTING ORACLE EXPERIMENT (100% SUPERVISED)")
    print(f"   Training Size: {INIT_SIZE} images | 3-Fold CV")
    print("=======================================================\n")

    os.makedirs(EXP_DIR, exist_ok=True)

    # Create the CSV header if the file does not exist yet.
    if not os.path.exists(CSV_EXP_PATH):
        df_init = pd.DataFrame(
            columns=[
                "initial_size",
                "fold",
                "round",
                "train_size",
                "unlabeled_left",
                "mAP@50",
                "mAP@50-95"
            ]
        )

        df_init.to_csv(
            CSV_EXP_PATH,
            index=False
        )

    # Load the dataset and correct image paths.
    df_all = pd.read_csv(METADATA_CSV)

    df_all["image_path"] = (
        df_all["image_path"]
        .str.replace("D:", "C:", regex=False)
    )

    for fold in range(3):
        print(
            f"\n>>> EXECUTING FOLD {fold}/2 "
            f"(100% SUPERVISED) <<<"
        )

        fold_dir = os.path.join(
            EXP_DIR,
            f"fold_{fold}"
        )

        # Validation split (4000 fixed images from the fold)
        # and training split (approximately 16000 remaining images).
        df_val = df_all[df_all["fold"] == fold].copy()

        df_train = df_all[df_all["fold"] != fold].copy()

        # Temporary validation directories.
        temp_val_dir = os.path.join(
            fold_dir,
            "temp_val"
        )

        val_img_dir = os.path.join(
            temp_val_dir,
            "images"
        )

        val_lbl_dir = os.path.join(
            temp_val_dir,
            "labels"
        )

        export_subset(
            df_val,
            val_img_dir,
            val_lbl_dir
        )

        # Temporary training directories.
        round_dir = os.path.join(
            fold_dir,
            "round_0"
        )

        temp_train_dir = os.path.join(
            round_dir,
            "temp_train"
        )

        train_img_dir = os.path.join(
            temp_train_dir,
            "images"
        )

        train_lbl_dir = os.path.join(
            temp_train_dir,
            "labels"
        )

        yaml_path = os.path.join(
            round_dir,
            "dataset.yaml"
        )

        export_subset(
            df_train,
            train_img_dir,
            train_lbl_dir
        )

        setup_yaml(
            yaml_path,
            train_img_dir,
            val_img_dir
        )

        # Model training.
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
            verbose=False
        )

        # Evaluation on the validation set.
        best_weights = os.path.join(
            round_dir,
            "train_run",
            "weights",
            "best.pt"
        )

        trained_model = YOLO(best_weights)

        metrics = trained_model.val(
            verbose=False
        )

        # Register results in the 16000-sample experiment CSV.
        new_row = pd.DataFrame([{
            "initial_size": INIT_SIZE,
            "fold": fold,
            "round": 0,
            "train_size": len(df_train),
            "unlabeled_left": 0,
            "mAP@50": metrics.box.map50,
            "mAP@50-95": metrics.box.map
        }])

        new_row.to_csv(
            CSV_EXP_PATH,
            mode="a",
            header=False,
            index=False
        )

        print(
            f"[OK] Fold {fold} completed | "
            f"mAP@50-95: {metrics.box.map:.4f}"
        )

        # Disk cleanup.
        if os.path.exists(temp_train_dir):
            shutil.rmtree(temp_train_dir)

        if os.path.exists(temp_val_dir):
            shutil.rmtree(temp_val_dir)

    print(
        f"\n[SUCCESS] Oracle experiment completed "
        f"and saved to: {CSV_EXP_PATH}"
    )


if __name__ == "__main__":
    main()

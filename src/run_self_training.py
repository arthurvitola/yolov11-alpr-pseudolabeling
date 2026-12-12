
import os
import shutil
import time

import pandas as pd
import psutil
import yaml
from ultralytics import YOLO


# ================= SYSTEM RESOURCE RESTRICTIONS =================
try:
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception as error:
    print(
        f"[WARNING] Could not change process priority: {error}"
    )


# ================= GENERAL CONFIGURATION =================
METADATA_CSV = r"C:\artigos\cotb2027\dataset_yolo\dataset_metadata.csv"
BASE_WORK_DIR = r"C:\artigos\cotb2027\active_learning_workspace"

EXPERIMENT_SIZES = [500, 1000, 2000, 4000, 8000]
K_FOLDS = 3
MAX_ROUNDS = 3
CONF_THRESHOLD = 0.90
EPOCHS_PER_ROUND = 20

os.makedirs(BASE_WORK_DIR, exist_ok=True)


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
    dest_labels: str,
    write_pseudo: bool = False
) -> None:
    """
    Exports a dataset subset using hard links or file copies.

    Args:
        df_subset: DataFrame containing the selected dataset samples.
        dest_images: Destination directory for images.
        dest_labels: Destination directory for YOLO annotations.
        write_pseudo: Whether to use pseudo-labels when available.
    """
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
            encoding="utf-8"
        ) as file:
            file.write(str(annotation) + "\n")


def run_single_experiment(
    initial_size: int,
    df_all: pd.DataFrame
) -> pd.DataFrame:
    """
    Executes a single experiment across all cross-validation folds.

    Args:
        initial_size: Initial number of labeled training samples.
        df_all: DataFrame containing the complete dataset metadata.

    Returns:
        DataFrame containing the experiment results.
    """
    print("\n=======================================================")
    print(
        f"   STARTING EXPERIMENT: INITIAL_TRAIN_SIZE = {initial_size}"
    )
    print("=======================================================\n")

    exp_dir = os.path.join(
        BASE_WORK_DIR,
        f"exp_init_{initial_size}"
    )
    os.makedirs(exp_dir, exist_ok=True)

    csv_exp_path = os.path.join(
        exp_dir,
        f"results_init_{initial_size}.csv"
    )

    results_log = []

    start_time = time.time()
    rounds_executed = 0

    for fold in range(K_FOLDS):
        print(
            f"\n>>>> [INIT {initial_size}] "
            f"FOLD {fold + 1}/{K_FOLDS} <<<<"
        )

        df_val = df_all[df_all["fold"] == fold].copy()

        df_train_pool = (
            df_all[df_all["fold"] != fold]
            .copy()
        )

        df_train_pool = (
            df_train_pool.sample(
                frac=1,
                random_state=42
            )
            .reset_index(drop=True)
        )

        # Adjust the requested quantity if the available pool is smaller.
        actual_init_size = min(
            initial_size,
            len(df_train_pool)
        )

        labeled_pool = (
            df_train_pool.iloc[:actual_init_size]
            .copy()
            .reset_index(drop=True)
        )

        unlabeled_pool = (
            df_train_pool.iloc[actual_init_size:]
            .copy()
            .reset_index(drop=True)
        )

        unlabeled_pool["pseudo_label"] = None

        fold_dir = os.path.join(
            exp_dir,
            f"fold_{fold}"
        )

        # Temporary validation directory structure.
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

        for round_idx in range(MAX_ROUNDS):
            rounds_executed += 1

            print(
                f"\n--- [Init {initial_size}] "
                f"Fold {fold} | Round {round_idx} | "
                f"Training: {len(labeled_pool)} images ---"
            )

            round_dir = os.path.join(
                fold_dir,
                f"round_{round_idx}"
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
                labeled_pool,
                train_img_dir,
                train_lbl_dir,
                write_pseudo=True
            )

            setup_yaml(
                yaml_path,
                train_img_dir,
                val_img_dir
            )

            # 1. Model training.
            model = YOLO("yolo11n.pt")

            model.train(
                data=yaml_path,
                epochs=EPOCHS_PER_ROUND,  # 20
                patience=4,              # Stop after 4 epochs without relevant improvement.
                imgsz=640,
                batch=16,                # 8
                device=0,
                workers=2,               # 2
                project=round_dir,
                name="train_run",
                verbose=False
            )

            # 2. Evaluation on the validation set.
            best_weights = os.path.join(
                round_dir,
                "train_run",
                "weights",
                "best.pt"
            )

            trained_model = YOLO(best_weights)
            metrics = trained_model.val(verbose=False)

            # Individual round results logging.
            results_log.append({
                "initial_size": initial_size,
                "fold": fold,
                "round": round_idx,
                "train_size": len(labeled_pool),
                "unlabeled_left": len(unlabeled_pool),
                "mAP@50": metrics.box.map50,
                "mAP@50-95": metrics.box.map
            })

            pd.DataFrame(results_log).to_csv(
                csv_exp_path,
                index=False
            )

            # 3. Generate pseudo-labels if this is not the last
            # round and unlabeled samples are still available.
            if (
                round_idx < MAX_ROUNDS - 1
                and len(unlabeled_pool) > 0
            ):
                print(
                    f"Generating pseudo-labels for "
                    f"{len(unlabeled_pool)} images..."
                )

                new_labels_count = 0
                indexes_to_move = []

                for idx, row in unlabeled_pool.iterrows():
                    results = trained_model.predict(
                        row["image_path"],
                        verbose=False
                    )[0]

                    boxes = results.boxes

                    if len(boxes) > 0:
                        high_conf = boxes[
                            boxes.conf >= CONF_THRESHOLD
                        ]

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

                            unlabeled_pool.at[
                                idx,
                                "pseudo_label"
                            ] = "\n".join(pseudo_lines)

                            indexes_to_move.append(idx)
                            new_labels_count += 1

                print(
                    f"Approved images "
                    f"(Conf >= {CONF_THRESHOLD}): "
                    f"{new_labels_count}"
                )

                if new_labels_count > 0:
                    approved_df = (
                        unlabeled_pool.loc[indexes_to_move]
                        .copy()
                    )

                    labeled_pool = (
                        pd.concat([labeled_pool, approved_df])
                        .reset_index(drop=True)
                    )

                    unlabeled_pool = (
                        unlabeled_pool.drop(indexes_to_move)
                        .reset_index(drop=True)
                    )

            # 4. DISK CLEANUP: Remove temporary training image
            # directories to save disk space.
            if os.path.exists(temp_train_dir):
                shutil.rmtree(temp_train_dir)

            elapsed = time.time() - start_time
            avg_round_time = elapsed / rounds_executed

            print(
                f"[Overall ETA Exp {initial_size}] "
                f"Elapsed: {elapsed / 3600:.2f}h | "
                f"Average per round: "
                f"{avg_round_time / 60:.2f} min"
            )

        # Remove the temporary validation dataset after the fold ends.
        if os.path.exists(temp_val_dir):
            shutil.rmtree(temp_val_dir)

    return pd.DataFrame(results_log)


def consolidate_results() -> None:
    """
    Consolidates experiment results into global and summary CSV files.

    Args:
        None.
    """
    print("\n=======================================================")
    print("   CONSOLIDATING FINAL RESULTS FOR THE PAPER")
    print("=======================================================\n")

    all_dfs = []

    for size in EXPERIMENT_SIZES:
        csv_path = os.path.join(
            BASE_WORK_DIR,
            f"exp_init_{size}",
            f"results_init_{size}.csv"
        )

        if os.path.exists(csv_path):
            all_dfs.append(pd.read_csv(csv_path))

    if not all_dfs:
        print("No results found for consolidation.")
        return

    df_global = pd.concat(
        all_dfs,
        ignore_index=False
    )

    # Save the complete raw results log.
    df_global.to_csv(
        os.path.join(
            BASE_WORK_DIR,
            "overall_raw_results.csv"
        ),
        index=False
    )

    # Generate the final aggregated table with Mean ± Standard
    # Deviation by Initial Training Size and Round.
    summary = (
        df_global.groupby(["initial_size", "round"])
        .agg(
            mean_train_size=("train_size", "mean"),
            mean_mAP50=("mAP@50", "mean"),
            std_mAP50=("mAP@50", "std"),
            mean_mAP50_95=("mAP@50-95", "mean"),
            std_mAP50_95=("mAP@50-95", "std")
        )
        .reset_index()
    )

    summary["mAP@50 (Mean±SD)"] = summary.apply(
        lambda row: (
            f"{row['mean_mAP50']:.4f} ± "
            f"{row['std_mAP50']:.4f}"
        ),
        axis=1
    )

    summary["mAP@50-95 (Mean±SD)"] = summary.apply(
        lambda row: (
            f"{row['mean_mAP50_95']:.4f} ± "
            f"{row['std_mAP50_95']:.4f}"
        ),
        axis=1
    )

    summary_path = os.path.join(
        BASE_WORK_DIR,
        "consolidated_paper_table.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print(
        f"Paper-ready table saved to: {summary_path}"
    )


def main() -> None:
    """
    Executes all experiments and consolidates their results.

    Args:
        None.
    """
    df_all = pd.read_csv(METADATA_CSV)

    df_all["image_path"] = (
        df_all["image_path"]
        .str.replace("D:", "C:", regex=False)
    )

    for size in EXPERIMENT_SIZES:
        run_single_experiment(
            size,
            df_all
        )

    consolidate_results()

    print(
        "\n EXPERIMENT BATCH COMPLETED SUCCESSFULLY!"
    )


if __name__ == "__main__":
    main()

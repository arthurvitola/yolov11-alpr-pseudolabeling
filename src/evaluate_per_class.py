
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO


# ================= PATH CONFIGURATION =================
BASE_DIR = r"C:\artigos\cotb2027\active_learning_workspace"
METADATA_CSV = r"C:\artigos\cotb2027\dataset_yolo\dataset_metadata.csv"
TEMP_DIR = r"C:\artigos\cotb2027\pipeline\temp_eval_val"


# ================= EXPERIMENT SCENARIOS =================
SCENARIOS = [
    (500, 2, "500 (R2)"),
    (1000, 2, "1,000 (R2 - Sweet Spot)"),
    (2000, 2, "2,000 (R2)"),
    (4000, 2, "4,000 (R2)"),
    (8000, 2, "8,000 (R2)"),
    (16000, 0, "16,000 (Oracle)"),
]

FOLDS = [0, 1, 2]

# Class order must match the previous training scripts.
CLASSES = [
    "cars-br",
    "cars-me",
    "motorcycles-br",
    "motorcycles-me"
]

CLASS_NAMES = {
    0: "cars-br",
    1: "cars-me",
    2: "motorcycles-br",
    3: "motorcycles-me"
}


def resolve_image_path(image_path: str) -> str:
    """
    Resolves the actual image path, handling dataset relocation.

    Args:
        image_path: Original image path stored in the metadata.

    Returns:
        Valid image path, replacing drive D: with C: when necessary.
    """
    if os.path.exists(image_path):
        return image_path

    # Handle dataset relocation from drive D: to drive C:.
    corrected_path = (
        "C:" + image_path[2:]
        if image_path.upper().startswith("D:")
        else image_path
    )

    return corrected_path


def prepare_validation_folds(
    df_meta: pd.DataFrame,
    temp_dir: str
) -> dict:
    """
    Prepares temporary validation datasets for all cross-validation folds.

    Args:
        df_meta: DataFrame containing the complete dataset metadata.
        temp_dir: Temporary directory for validation images and labels.

    Returns:
        Dictionary mapping each fold to its YAML configuration path.
    """
    os.makedirs(temp_dir, exist_ok=True)

    val_yamls = {}

    for fold in FOLDS:
        df_val = df_meta[df_meta["fold"] == fold].copy()

        print(
            f"Fold {fold}: "
            f"{len(df_val)} validation images found."
        )

        # Create mirrored directories containing validation images and labels.
        fold_val_dir = os.path.join(
            temp_dir,
            f"fold_{fold}"
        )

        fold_val_img_dir = os.path.join(
            fold_val_dir,
            "images"
        )

        fold_val_lbl_dir = os.path.join(
            fold_val_dir,
            "labels"
        )

        os.makedirs(fold_val_img_dir, exist_ok=True)
        os.makedirs(fold_val_lbl_dir, exist_ok=True)

        img_list_txt = os.path.join(
            temp_dir,
            f"val_fold_{fold}.txt"
        )

        with open(
            img_list_txt,
            "w",
            encoding="utf-8"
        ) as file_list:

            for _, row in df_val.iterrows():
                src_img = row["real_image_path"]

                # Generate unique filenames to avoid collisions
                # between directories such as cars-br and cars-me.
                class_folder = os.path.basename(
                    os.path.dirname(src_img)
                )

                image_name = (
                    f"{class_folder}_{os.path.basename(src_img)}"
                )

                dst_img = os.path.join(
                    fold_val_img_dir,
                    image_name
                )

                dst_lbl = os.path.join(
                    fold_val_lbl_dir,
                    os.path.splitext(image_name)[0] + ".txt"
                )

                if not os.path.exists(dst_img):
                    try:
                        # Instant hard link without additional disk usage.
                        os.link(src_img, dst_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)

                if not os.path.exists(dst_lbl):
                    with open(
                        dst_lbl,
                        "w",
                        encoding="utf-8"
                    ) as label_file:
                        label_file.write(
                            str(row["yolo_annotation"]).strip() + "\n"
                        )

                file_list.write(dst_img + "\n")

        # Create the YOLO dataset configuration.
        yaml_path = os.path.join(
            temp_dir,
            f"dataset_fold_{fold}.yaml"
        )

        yaml_content = {
            "path": fold_val_dir,
            "train": "images",
            "val": "images",
            "names": CLASS_NAMES
        }

        with open(
            yaml_path,
            "w",
            encoding="utf-8"
        ) as yaml_file:
            yaml.dump(
                yaml_content,
                yaml_file,
                default_flow_style=False
            )

        val_yamls[fold] = yaml_path

    return val_yamls


def evaluate_per_class(
    base_dir: str,
    val_yamls: dict
) -> pd.DataFrame:
    """
    Evaluates each experiment scenario across all validation folds.

    Args:
        base_dir: Base directory containing the experiment results.
        val_yamls: Dictionary containing validation YAML paths by fold.

    Returns:
        DataFrame containing per-class mAP@50-95 results.
    """
    records = []

    print("\nStarting per-class evaluation across the three folds...")

    for init_size, target_round, scenario_label in SCENARIOS:
        exp_dir = os.path.join(
            base_dir,
            f"exp_init_{init_size}"
        )

        for fold in FOLDS:
            weights_path = os.path.join(
                exp_dir,
                f"fold_{fold}",
                f"round_{target_round}",
                "train_run",
                "weights",
                "best.pt"
            )

            if not os.path.exists(weights_path):
                print(
                    f"[WARNING] Weights not found: {weights_path}"
                )
                continue

            print(
                f"Evaluating: exp_init_{init_size} | "
                f"Fold {fold} | Round {target_round}..."
            )

            model = YOLO(weights_path)

            metrics = model.val(
                data=val_yamls[fold],
                imgsz=640,
                batch=8,
                workers=0,
                verbose=False
            )

            # Map results using the class indices defined in the YAML.
            class_maps = metrics.box.maps

            row = {
                "initial_size": init_size,
                "scenario": scenario_label,
                "fold": fold,
                "round": target_round
            }

            for idx, class_name in enumerate(CLASSES):
                row[class_name] = float(class_maps[idx])

            records.append(row)

    return pd.DataFrame(records)


def consolidate_results(
    df_raw: pd.DataFrame,
    base_dir: str
) -> pd.DataFrame:
    """
    Consolidates raw per-class evaluation results into mean and
    standard deviation statistics for each experiment scenario.

    Args:
        df_raw: DataFrame containing raw per-class evaluation results.
        base_dir: Base directory for saving consolidated results.

    Returns:
        DataFrame containing consolidated per-class statistics.
    """
    raw_results_path = os.path.join(
        base_dir,
        "per_class_raw_results.csv"
    )

    df_raw.to_csv(
        raw_results_path,
        index=False
    )

    summary_records = []

    for init_size, target_round, scenario_label in SCENARIOS:
        subset = df_raw[
            df_raw["initial_size"] == init_size
        ]

        if subset.empty:
            continue

        item = {
            "initial_size": init_size,
            "scenario": scenario_label
        }

        for class_name in CLASSES:
            item[f"{class_name}_mean"] = (
                subset[class_name].mean()
            )

            item[f"{class_name}_std"] = (
                subset[class_name].std()
            )

        summary_records.append(item)

    df_summary = pd.DataFrame(summary_records)

    summary_path = os.path.join(
        base_dir,
        "per_class_consolidated_results.csv"
    )

    df_summary.to_csv(
        summary_path,
        index=False
    )

    print("\n=== PER-CLASS SUMMARY (MEAN mAP@50-95) ===")

    mean_columns = [
        f"{class_name}_mean"
        for class_name in CLASSES
    ]

    print(
        df_summary[["scenario"] + mean_columns]
        .to_string(index=False)
    )

    return df_summary


def generate_comparison_plot(
    df_summary: pd.DataFrame,
    base_dir: str
) -> None:
    """
    Generates and saves the per-class comparison chart in PDF and PNG.

    Args:
        df_summary: DataFrame containing consolidated per-class metrics.
        base_dir: Directory where the generated figures will be saved.
    """
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 3.8),
        dpi=300
    )

    x = np.arange(len(CLASSES))

    n_bars = len(df_summary)

    total_width = 0.82
    bar_width = total_width / n_bars

    colors = [
        "#d62728",
        "#2ca02c",
        "#4D79A8",
        "#C4842D",
        "#9467bd",
        "#1D3557"
    ]

    for i, (_, row) in enumerate(df_summary.iterrows()):
        means = [
            row[f"{class_name}_mean"]
            for class_name in CLASSES
        ]

        stds = [
            row[f"{class_name}_std"]
            for class_name in CLASSES
        ]

        offset = (
            i - (n_bars - 1) / 2
        ) * bar_width

        edge_width = (
            1.1
            if row["initial_size"] in [1000, 16000]
            else 0.5
        )

        ax.bar(
            x + offset,
            means,
            bar_width,
            yerr=stds,
            capsize=2,
            label=row["scenario"],
            color=colors[i % len(colors)],
            edgecolor="black",
            linewidth=edge_width,
            error_kw={"elinewidth": 0.8}
        )

    ax.set_ylabel(
        "Mean mAP@50-95 (± SD)",
        fontsize=10,
        fontweight="bold"
    )

    ax.set_title(
        "Per-Class Localization Accuracy Across Initial Annotation Budgets",
        fontsize=10.5,
        fontweight="bold",
        pad=10
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        CLASSES,
        fontsize=9.5,
        fontweight="bold"
    )

    mean_columns = [
        f"{class_name}_mean"
        for class_name in CLASSES
    ]

    y_min = max(
        0.80,
        df_summary[mean_columns].min().min() - 0.025
    )

    ax.set_ylim(y_min, 0.975)

    ax.legend(
        loc="lower right",
        fontsize=7.5,
        ncol=2,
        frameon=True
    )

    plt.tight_layout()

    out_pdf = os.path.join(
        base_dir,
        "per_class_comparison_cotb2027.pdf"
    )

    out_png = os.path.join(
        base_dir,
        "per_class_comparison_cotb2027.png"
    )

    plt.savefig(
        out_pdf,
        bbox_inches="tight"
    )

    plt.savefig(
        out_png,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nFigures successfully saved:\n"
        f"  - {out_pdf}\n"
        f"  - {out_png}"
    )


def main() -> None:
    """
    Executes the complete per-class evaluation pipeline.

    Args:
        None.
    """
    print("Loading dataset_metadata.csv...")

    df_meta = pd.read_csv(METADATA_CSV)

    # Resolve image paths in case the dataset was relocated.
    df_meta["real_image_path"] = (
        df_meta["image_path"]
        .apply(resolve_image_path)
    )

    # Prepare validation datasets for all folds.
    val_yamls = prepare_validation_folds(
        df_meta,
        TEMP_DIR
    )

    # Evaluate all experiment scenarios.
    df_raw = evaluate_per_class(
        BASE_DIR,
        val_yamls
    )

    # Consolidate per-class evaluation results.
    df_summary = consolidate_results(
        df_raw,
        BASE_DIR
    )

    # Generate the comparison figures.
    if not df_summary.empty:
        generate_comparison_plot(
            df_summary,
            BASE_DIR
        )

    # Remove temporary validation directories.
    shutil.rmtree(
        TEMP_DIR,
        ignore_errors=True
    )

    print("\n[SUCCESS] Per-class evaluation pipeline completed!")


if __name__ == "__main__":
    main()

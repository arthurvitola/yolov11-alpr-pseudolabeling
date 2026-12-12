import argparse
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO


# ================= PATH CONFIGURATION =================
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "rodosol_alpr"
DEFAULT_SPLITS_CSV = REPO_ROOT / "splits" / "dataset_splits_3fold.csv"
DEFAULT_WORK_DIR = REPO_ROOT / "workspace"
DEFAULT_TEMP_DIR = REPO_ROOT / "temp_eval_val"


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

CLASSES = [
    "cars-me",
    "cars-br",
    "motorcycle-me",
    "motorcycle-br",
]

CLASS_NAMES = {
    0: "cars-me",
    1: "cars-br",
    2: "motorcycle-me",
    3: "motorcycle-br",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-Class Evaluation across 3 Folds"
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
        help="Directory containing trained experiment runs",
    )
    return parser.parse_args()


def prepare_validation_folds(df_meta: pd.DataFrame, temp_dir: str) -> dict:
    """Prepares temporary validation datasets for all cross-validation folds."""
    os.makedirs(temp_dir, exist_ok=True)
    val_yamls = {}

    for fold in FOLDS:
        df_val = df_meta[df_meta["fold"] == fold].copy()
        print(f"Fold {fold}: {len(df_val)} validation images found.")

        fold_val_dir = os.path.join(temp_dir, f"fold_{fold}")
        fold_val_img_dir = os.path.join(fold_val_dir, "images")
        fold_val_lbl_dir = os.path.join(fold_val_dir, "labels")
        os.makedirs(fold_val_img_dir, exist_ok=True)
        os.makedirs(fold_val_lbl_dir, exist_ok=True)

        img_list_txt = os.path.join(temp_dir, f"val_fold_{fold}.txt")

        with open(img_list_txt, "w", encoding="utf-8") as file_list:
            for _, row in df_val.iterrows():
                src_img = row["real_image_path"]
                class_folder = os.path.basename(os.path.dirname(src_img))
                image_name = f"{class_folder}_{os.path.basename(src_img)}"

                dst_img = os.path.join(fold_val_img_dir, image_name)
                dst_lbl = os.path.join(
                    fold_val_lbl_dir,
                    os.path.splitext(image_name)[0] + ".txt",
                )

                if not os.path.exists(dst_img):
                    try:
                        os.link(src_img, dst_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)

                if not os.path.exists(dst_lbl):
                    with open(dst_lbl, "w", encoding="utf-8") as label_file:
                        label_file.write(
                            str(row["yolo_annotation"]).strip() + "\n"
                        )

                file_list.write(dst_img + "\n")

        yaml_path = os.path.join(temp_dir, f"dataset_fold_{fold}.yaml")
        yaml_content = {
            "path": fold_val_dir,
            "train": "images",
            "val": "images",
            "names": CLASS_NAMES,
        }

        with open(yaml_path, "w", encoding="utf-8") as yaml_file:
            yaml.dump(yaml_content, yaml_file, default_flow_style=False)

        val_yamls[fold] = yaml_path

    return val_yamls


def evaluate_per_class(base_dir: str, val_yamls: dict) -> pd.DataFrame:
    """Evaluates each experiment scenario across all validation folds."""
    records = []
    print("\nStarting per-class evaluation across the three folds...")

    for init_size, target_round, scenario_label in SCENARIOS:
        exp_dir = os.path.join(base_dir, f"exp_init_{init_size}")

        for fold in FOLDS:
            weights_path = os.path.join(
                exp_dir,
                f"fold_{fold}",
                f"round_{target_round}",
                "train_run",
                "weights",
                "best.pt",
            )

            if not os.path.exists(weights_path):
                print(f"[WARNING] Weights not found: {weights_path}")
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
                verbose=False,
            )

            class_maps = metrics.box.maps
            row = {
                "initial_size": init_size,
                "scenario": scenario_label,
                "fold": fold,
                "round": target_round,
            }

            for idx, class_name in enumerate(CLASSES):
                row[class_name] = float(class_maps[idx])

            records.append(row)

    return pd.DataFrame(records)


def consolidate_results(
    df_raw: pd.DataFrame, base_dir: str
) -> pd.DataFrame:
    """Consolidates raw per-class evaluation results into mean and SD."""
    raw_results_path = os.path.join(base_dir, "per_class_raw_results.csv")
    df_raw.to_csv(raw_results_path, index=False)

    summary_records = []
    for init_size, _, scenario_label in SCENARIOS:
        subset = df_raw[df_raw["initial_size"] == init_size]
        if subset.empty:
            continue

        item = {
            "initial_size": init_size,
            "scenario": scenario_label,
        }

        for class_name in CLASSES:
            item[f"{class_name}_mean"] = subset[class_name].mean()
            item[f"{class_name}_std"] = subset[class_name].std()

        summary_records.append(item)

    df_summary = pd.DataFrame(summary_records)
    summary_path = os.path.join(base_dir, "per_class_consolidated_results.csv")
    df_summary.to_csv(summary_path, index=False)

    print("\n=== PER-CLASS SUMMARY (MEAN mAP@50-95) ===")
    mean_columns = [f"{class_name}_mean" for class_name in CLASSES]
    print(df_summary[["scenario"] + mean_columns].to_string(index=False))

    return df_summary


def generate_comparison_plot(df_summary: pd.DataFrame, base_dir: str) -> None:
    """Generates and saves the per-class comparison chart in PDF and PNG."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=300)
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
        "#1D3557",
    ]

    for i, (_, row) in enumerate(df_summary.iterrows()):
        means = [row[f"{class_name}_mean"] for class_name in CLASSES]
        stds = [row[f"{class_name}_std"] for class_name in CLASSES]
        offset = (i - (n_bars - 1) / 2) * bar_width
        edge_width = 1.1 if row["initial_size"] in [1000, 16000] else 0.5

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
            error_kw={"elinewidth": 0.8},
        )

    ax.set_ylabel("Mean mAP@50-95 (± SD)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Per-Class Localization Accuracy Across Initial Annotation Budgets",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, fontsize=9.5, fontweight="bold")

    mean_columns = [f"{class_name}_mean" for class_name in CLASSES]
    y_min = max(0.80, df_summary[mean_columns].min().min() - 0.025)
    ax.set_ylim(y_min, 0.975)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True)

    plt.tight_layout()
    out_pdf = os.path.join(base_dir, "per_class_comparison.pdf")
    out_png = os.path.join(base_dir, "per_class_comparison.png")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print(
        f"\nFigures successfully saved:\n"
        f"  - {out_pdf}\n"
        f"  - {out_png}"
    )


def main() -> None:
    args = parse_args()
    base_dir = str(args.work_dir)
    temp_dir = str(DEFAULT_TEMP_DIR)

    print("Loading splits CSV...")
    df_meta = pd.read_csv(args.splits)
    df_meta["real_image_path"] = df_meta["relative_image_path"].apply(
        lambda rel: str(args.data_root / rel)
    )

    val_yamls = prepare_validation_folds(df_meta, temp_dir)
    df_raw = evaluate_per_class(base_dir, val_yamls)

    if not df_raw.empty:
        df_summary = consolidate_results(df_raw, base_dir)
        if not df_summary.empty:
            generate_comparison_plot(df_summary, base_dir)

    shutil.rmtree(temp_dir, ignore_errors=True)
    print("\n[SUCCESS] Per-class evaluation pipeline completed!")


if __name__ == "__main__":
    main()
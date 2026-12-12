
import os

import pandas as pd


# ================= CONFIGURATION =================
BASE_WORK_DIR = r"C:\artigos\cotb2027\active_learning_workspace"

# Include the 16000-sample Oracle experiment.
EXPERIMENT_SIZES = [16000, 8000, 4000, 2000, 1000, 500]


def consolidate_results_complete() -> None:
    """
    Consolidates all experiment results, including the Oracle scenario.

    Args:
        None.
    """
    print("\n=======================================================")
    print("   CONSOLIDATING COMPLETE FINAL RESULTS (WITH ORACLE)")
    print("=======================================================\n")

    all_dfs = []

    for size in EXPERIMENT_SIZES:
        csv_path = os.path.join(
            BASE_WORK_DIR,
            f"exp_init_{size}",
            f"results_init_{size}.csv"
        )

        if os.path.exists(csv_path):
            try:
                # utf-8-sig removes an invisible BOM if present.
                df = pd.read_csv(
                    csv_path,
                    encoding="utf-8-sig"
                )

                df.columns = [
                    str(column)
                    .strip()
                    .lower()
                    .replace("\ufeff", "")
                    for column in df.columns
                ]

                df = df.dropna(how="all")

                all_dfs.append(df)

                print(
                    f"[OK] {len(df)} rows loaded from: "
                    f"results_init_{size}.csv"
                )

            except Exception as error:
                print(
                    f"[ERROR] Failed to read {csv_path}: {error}"
                )

        else:
            print(
                f"[WARNING] File not found: {csv_path}"
            )

    if not all_dfs:
        print("\nNo CSV files were found for consolidation.")
        return

    # Merge all DataFrames.
    df_global = pd.concat(
        all_dfs,
        ignore_index=True
    )

    # Save the complete raw results history.
    raw_path = os.path.join(
        BASE_WORK_DIR,
        "overall_raw_results.csv"
    )

    df_global.to_csv(
        raw_path,
        index=False
    )

    print(
        f"\n[1/2] Unified raw log saved to: {raw_path}"
    )

    # Flexible column mapping.
    init_column = [
        column
        for column in df_global.columns
        if "initial" in column or "init" in column
    ][0]

    round_column = [
        column
        for column in df_global.columns
        if "round" in column
    ][0]

    map50_column = [
        column
        for column in df_global.columns
        if "map@50" in column and "95" not in column
    ][0]

    map50_95_column = [
        column
        for column in df_global.columns
        if "50-95" in column or "95" in column
    ][0]

    train_column = [
        column
        for column in df_global.columns
        if "train" in column
    ][0]

    # Force numeric conversion.
    df_global[init_column] = pd.to_numeric(
        df_global[init_column]
    )

    df_global[round_column] = pd.to_numeric(
        df_global[round_column]
    )

    df_global[map50_column] = pd.to_numeric(
        df_global[map50_column]
    )

    df_global[map50_95_column] = pd.to_numeric(
        df_global[map50_95_column]
    )

    # Group by initial training size and round.
    # Calculate mean and standard deviation across the three folds.
    summary = (
        df_global.groupby(
            [init_column, round_column]
        )
        .agg(
            mean_train_size=(train_column, "mean"),
            mean_mAP50=(map50_column, "mean"),
            std_mAP50=(map50_column, "std"),
            mean_mAP50_95=(map50_95_column, "mean"),
            std_mAP50_95=(map50_95_column, "std")
        )
        .reset_index()
    )

    # Standardized formatting for scientific publication.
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
        f"[2/2] Final table saved to: {summary_path}\n"
    )

    print("--- COMPLETE TABLE INCLUDING ORACLE (16000) ---")

    print(
        summary[
            [
                init_column,
                round_column,
                "mean_train_size",
                "mAP@50 (Mean±SD)",
                "mAP@50-95 (Mean±SD)"
            ]
        ]
    )


if __name__ == "__main__":
    consolidate_results_complete()

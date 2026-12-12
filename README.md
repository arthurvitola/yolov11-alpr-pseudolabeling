# Iterative Pseudo-Labeling on YOLOv11 for Automatic License Plate Recognition (ALPR)

Official implementation and experimental splits for the paper:  
**"Pseudo-labeling on YOLOv11 as an accelerator on the annotation process of ALPR projects"** *(XVIII Computer on the Beach — COTB 2027)*.

## Overview
This repository provides the deterministic 3-fold cross-validation splits, initial annotation budget partitions ($L_0 \in \{500, 1{,}000, 2{,}000, 4{,}000, 8{,}000\}$ with `seed=42`), iterative self-training scripts ($\tau = 0.90$), and pretrained **YOLOv11n** weights for license plate detection and classification across four categories (`cars-me`, `cars-br`, `motorcycle-me`, `motorcycle-br`).

## Repository Structure
```text
├── configs/
│   └── rodosol_alpr.yaml          # Dataset class configuration
├── splits/
│   ├── dataset_splits_3fold.csv   # Deterministic 3-fold partition
│   └── initial_budgets_seed42/    # Exact initial labeled subsets (L0)
├── src/
│   ├── run_self_training.py       # Iterative pseudo-labeling pipeline (r = 0, 1, 2)
│   ├── run_oracle.py              # Fully supervised upper bound (16,000 images)
│   ├── evaluate_per_class.py      # Per-class mAP@50-95 evaluation and plotting
│   └── consolidate_results.py     # Summary table aggregation (Mean ± SD)
└── weights/
    ├── sweet_spot_L1000_R2/       # Best trade-off weights (98.8% of Oracle mAP@50-95)
    └── oracle_L16000/             # Fully supervised reference weights
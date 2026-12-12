# Iterative Pseudo-Labeling on YOLOv11 for Automatic License Plate Recognition (ALPR)

Official implementation and experimental splits for the paper:  
**"Pseudo-labeling on YOLOv11 as an accelerator on the annotation process of ALPR projects"** *(XVIII Computer on the Beach — COTB 2027)*.

## Overview
This repository provides the deterministic 3-fold cross-validation splits, initial annotation budget partitions ($L_0 \in \{500, 1{,}000, 2{,}000, 4{,}000, 8{,}000\}$ with `seed=42`), iterative self-training scripts ($\tau = 0.90$), and pretrained **YOLOv11n** weights for license plate detection and classification across four categories (`cars-me`, `cars-br`, `motorcycle-me`, `motorcycle-br`).

## Repository Structure
```text
├── configs/
│   └── rodosol_alpr.yaml              # Dataset class configuration
├── splits/
│   ├── dataset_splits_3fold.csv       # Deterministic 3-fold partition
│   └── initial_budgets_seed42/        # Exact initial labeled subsets (L0)
├── src/
│   ├── run_self_training.py           # Iterative pseudo-labeling pipeline (r = 0, 1, 2)
│   ├── run_oracle.py                  # Fully supervised upper bound (16,000 images)
│   ├── evaluate_per_class.py          # Per-class mAP@50-95 evaluation and plotting
│   └── consolidate_results.py         # Summary table aggregation (Mean ± SD)
└── weights/
    ├── L500/<FOLD>/<ROUND>
    ├── L1000/<FOLD>/<ROUND>       
    ├── L2000/<FOLD>/<ROUND>
    ├── L4000/<FOLD>/<ROUND>
    ├── L8000/<FOLD>/<ROUND>        
    └── oracle_L16000/<FOLD>/ROUND_0   # Fully supervised reference weights
```

## Dataset Preparation

Experiments use the RodoSol-ALPR dataset (~20,000 images). Due to licensing restrictions, images are not redistributed here. 
1. Request the dataset from the original authors: https://github.com/raysonlaroca/rodosol-alpr-dataset.git.
2. Extract the dataset so images follow <dataset_root>/<class_folder>/<image_name>.jpg.

## Installation & Usage

```Bash
pip install -r requirements.txt
```

Run the iterative pseudo-labeling experiments:

```Bash
python src/run_self_training.py --data-root /path/to/rodosol_alpr --splits splits/dataset_splits_3fold.csv
```

## **Summary of Main Results**

*3-Fold Mean ± SD*

| Initial Budget (L0) | Round (R) | Avg. Training Size | mAP\@50         | mAP\@50–95      | % of Oracle |
| ------------------- | --------- | ------------------ | --------------- | --------------- | ----------- |
| 500                 | 2         | 15,191.7           | 0.9949 ± 0.0001 | 0.9238 ± 0.0107 | 97.4%       |
| 1,000 (Sweet Spot)  | 2         | 15,597.3           | 0.9950 ± 0.0000 | 0.9370 ± 0.0030 | 98.8%       |
| 2,000               | 2         | 15,850.3           | 0.9949 ± 0.0000 | 0.9374 ± 0.0011 | 98.8%       |
| 4,000               | 1         | 14,390.0           | 0.9950 ± 0.0001 | 0.9436 ± 0.0017 | 99.5%       |
| 8,000               | 1         | 15,532.7           | 0.9950 ± 0.0000 | 0.9452 ± 0.0015 | 99.7%       |
| 16,000 (Oracle)     | 0         | 16,000.0           | 0.9950 ± 0.0000 | 0.9485 ± 0.0014 | 100.0%      |
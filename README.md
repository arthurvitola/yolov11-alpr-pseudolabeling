yolov11-alpr-pseudolabeling/
├── README.md                          # Instruções, link oficial do RodoSol-ALPR, comandos e tabela de resultados
├── requirements.txt                   # ultralytics, torch, pandas, pyyaml, matplotlib, numpy, psutil
├── .gitignore                         # Ignorar datasets/ e runs/ locais
│
├── configs/
│   └── rodosol_alpr.yaml              # Template YAML com as 4 classes (cars-me, cars-br, motorcycle-me, motorcycle-br)
│
├── splits/                            # Partições determinísticas (garante reprodutibilidade exata sem subir as imagens!)
│   ├── dataset_splits_3fold.csv       # Apenas colunas: image_filename, class_name, fold (sem caminhos C:\ ou D:\)
│   └── initial_budgets_seed42/        # Listas exatas das amostras L0 usadas no Round 0 (500, 1k, 2k, 4k, 8k por fold)
│
├── src/
│   ├── run_self_training.py           # Seu run_bateria_experimentos.py (loop iterativo r=0,1,2 com tau=0.90)
│   ├── run_oracle.py                  # Seu run_oracle_1600.py (baseline 100% supervisionado)
│   ├── evaluate_per_class.py          # Seu validation_science.py (avaliação por classe + gráfico Fig. 5)
│   └── consolidate_results.py         # Seu gerar_tabela_final.py (agregação Média ± DP da Tabela 1)
│
└── weights/                           # Pesos treinados (.pt) leves (~5.5 MB cada no YOLOv11n)
    ├── sweet_spot_L1000_R2/
    │   ├── fold0_best.pt
    │   ├── fold1_best.pt
    │   └── fold2_best.pt
    └── oracle_L16000/
        ├── fold0_best.pt
        ├── fold1_best.pt
        └── fold2_best.pt
# Raw Datasets

Place the Rossmann Store Sales dataset files in this directory:

- `train.csv`
- `test.csv` (optional; for inference or a separate holdout)
- `store.csv`

The current application reads `data/raw/train.csv` and `data/raw/store.csv` by default. `test.csv` is optional and is not used by the current pipeline yet. All three dataset files are allowed by `.gitignore`, so they can be committed and pushed with the project. Other CSV files, including generated result CSVs, remain ignored.

Before committing the dataset to a public GitHub repository, verify that the Kaggle competition terms permit redistribution. GitHub's regular file-size limit is 100 MB per file; use Git LFS for larger files.

## Download Instructions

1. Download the **Rossmann Store Sales** dataset from Kaggle:
   https://www.kaggle.com/competitions/rossmann-store-sales/data
2. Extract `train.csv`, `store.csv`, and (if needed) `test.csv`.
3. Copy the files into `data/raw/` so the layout is:

```text
data/raw/
├── README.md
├── test.csv
├── store.csv
└── train.csv
```

Alternatively, pass custom file paths via CLI flags (`--data-dir`, `--train-path`, `--store-path`) or environment variables (`ROSSMANN_DATA_DIR`, `ROSSMANN_TRAIN_PATH`, `ROSSMANN_STORE_PATH`).

# Retail Store Sales Forecasting

Reproducible Python pipeline refactored from the original Jupyter/Colab notebook (`notebooks/retail_sales_exploration.ipynb`) for forecasting daily retail store sales on the **Rossmann Store Sales** dataset.

The pipeline preserves the exact ML architecture, feature engineering, chronological train/validation split, out-of-fold customer modeling, recursive forecasting loop, and evaluation metrics from the original notebook:

1. **Stage 1 (Customer Model):** `RandomForestRegressor` (`n_estimators=100`, `max_depth=25`, `min_samples_leaf=5`, `random_state=42`) trained with 5-fold chronological `TimeSeriesSplit` out-of-fold predictions for training the two-stage sales model, plus a final customer model trained on all open training rows for validation inference.
2. **Stage 2 (Sales Models):** `LinearRegression` models comparing:
   - **Baseline:** Business, calendar/cyclic, competition, Promo2, historical lag/rolling sales features, and one-hot encoded `Store`.
   - **Two-Stage:** All baseline features plus `PredictedCustomers` from Stage 1.
3. **Recursive Validation:** Day-by-day forecasting across the last 1 month of the dataset, updating each store's rolling/lag history with its own prior predictions (and `0.0` on closed days).

---

## Project Structure

```text
retail-store-sales-forecasting/
│
├── data/
│   ├── .gitkeep
│   └── raw/
│       └── README.md
│
├── notebooks/
│   └── retail_sales_exploration.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── training.py
│   ├── forecasting.py
│   └── evaluation.py
│
├── results/
│   └── README.md
│
├── download_data.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Clone the repository and move into its directory:

```bash
git clone https://github.com/Omar1Ahmed/Retail_Store_Sales_Forecasting.git
cd Retail_Store_Sales_Forecasting
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The downloader is already configured with the Google Drive file IDs for all
three datasets. Download and verify them:

```bash
python download_data.py
```

The script saves `train.csv`, `test.csv`, and `store.csv` to `data/raw/`.
Valid existing files are skipped; invalid files are replaced by a verified
download. Then run the existing forecasting pipeline:

```bash
python main.py
```

The pipeline reads `data/raw/train.csv` and `data/raw/store.csv` by default.
`test.csv` is downloaded as required but is not currently used by the pipeline.
Downloaded CSV files are excluded from Git.
If either pipeline input is missing when you run `python main.py`, it displays
the missing file and instructs you to run `python download_data.py`.

---

## Dataset Source & Placement

This project uses the **Rossmann Store Sales** dataset from Kaggle:

- Source: <https://www.kaggle.com/competitions/rossmann-store-sales/data>
- Required files: `train.csv`, `test.csv`, and `store.csv`

The downloader places all three files in `data/raw/`:

```text
data/raw/
├── test.csv
├── store.csv
└── train.csv
```

The CSV files are downloaded from the Google Drive IDs configured in
`download_data.py` and are excluded from Git.

---

## Python Environment Setup

Create and activate a virtual environment (Python 3.10+ recommended):

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

*(If you also want to open and explore `notebooks/retail_sales_exploration.ipynb`, install Jupyter separately via `pip install jupyter`.)*

---

## Configuration & Running the Project

Run the full end-to-end pipeline from the project root:

```bash
python main.py
```

### Configurable Dataset and Output Paths

By default, `main.py` reads `data/raw/train.csv` and `data/raw/store.csv` and writes results to `results/`. You can override these without editing code via CLI flags or environment variables:

```bash
# Using a custom dataset directory
python main.py --data-dir /path/to/rossmann_data

# Using explicit file paths and results directory
python main.py --train-path /path/to/train.csv --store-path /path/to/store.csv --results-dir /path/to/results
```

Supported environment variables (configured in `src/config.py`):
- `ROSSMANN_DATA_DIR`
- `ROSSMANN_TRAIN_PATH`
- `ROSSMANN_STORE_PATH`
- `ROSSMANN_RESULTS_DIR`

---

## Expected Execution Flow

1. **Load & Merge (`src/data_loader.py`):** Reads `train.csv` and `store.csv`, left-joins on `Store`, and parses `Date`.
2. **Preprocess (`src/preprocessing.py`):** Imputes `CompetitionDistance` with the global median, adds missingness/opening indicators, computes `CompetitionAgeMonths`, handles `Promo2` start dates and offsets, and one-hot encodes `StoreType`, `Assortment`, and `StateHoliday`.
3. **Feature Engineering (`src/features.py`):** Creates calendar/cyclic features (`MonthSin`, `MonthCos`, `DayOfWeekSin`, `DayOfWeekCos`), `DaysSinceStart`, `Promo2Active`, `CompetitionDistanceLog`, and per-store lag/rolling features (`SalesLag7`, `SalesLag14`, `SalesLag28`, `SalesRollingMean7`, `SalesRollingMean30`), then performs the chronological 1-month validation split.
4. **Model Training (`src/training.py`):** Generates 5-fold `TimeSeriesSplit` out-of-fold customer predictions with `RandomForestRegressor`, fits the final customer model on all open training data, and fits both the Baseline and Two-stage `LinearRegression` sales models with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder` on `Store`).
5. **Recursive Forecasting (`src/forecasting.py`):** Iterates chronologically across validation dates, predicts open-store sales day by day, and feeds each model's predictions back into its per-store history.
6. **Evaluation & Error Analysis (`src/evaluation.py`):** Prints and saves MAE, RMSE, R², model comparisons, daily/weekday/store error breakdowns, and top error cases to `results/`.

---

## Evaluation Metrics Produced

On the original Rossmann dataset (`31,303` open validation rows across 32 days from `2015-06-30` to `2015-07-31`), the original notebook produced:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Baseline | 871.40 | 1176.96 | 0.8488 |
| Two-stage | 827.91 | 1144.60 | 0.8570 |

Running `python main.py` prints these metrics and writes CSV summaries (`metrics_summary.csv`, `recursive_predictions.csv`, `model_comparison.csv`, `daily_errors.csv`, `weekday_errors.csv`, `store_errors.csv`, `largest_baseline_errors.csv`, `problem_store_info.csv`) into `results/`.

---

## Notes on Preserved ML Behavior

Per refactoring requirements, the existing ML logic was preserved without modification. Potential ML observations documented for future work:
- `CompetitionDistance` median imputation is computed across the merged dataset before the train/validation split (safe for static store metadata, though typically fit on training data only).
- Training uses ground-truth lagged sales while recursive validation feeds predicted sales back into the lag/rolling history (exposure bias over the 32-day horizon).
- `OneHotEncoder` on `Store` (`1,115` stores) alongside store-level static dummies (`StoreType_*`, `Assortment_*`, `CompetitionDistanceLog`, `Promo2`) introduces collinearity in unregularized `LinearRegression`.
- `Promo2AgeMissing` is computed during preprocessing but omitted from `BASE_FEATURES`, while `Promo2NotStarted` is included.

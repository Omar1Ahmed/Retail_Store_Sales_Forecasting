# Results Directory

Running `python main.py` saves evaluation outputs here (ignored by Git):

- `metrics_summary.csv`: MAE, RMSE, and R² for Baseline and Two-stage models.
- `recursive_predictions.csv`: Row-level recursive validation predictions (`Date`, `Store`, `ActualSales`, `BaselinePrediction`, `TwoStagePrediction`).
- `model_comparison.csv`: MAE, RMSE, and MeanError comparison table.
- `daily_errors.csv`: Per-date MAE, RMSE, mean actual sales, and mean predicted sales.
- `weekday_errors.csv`: Weekday (1–7) MAE and sales summary.
- `store_errors.csv`: Per-store MAE, relative MAE %, and mean error.
- `largest_baseline_errors.csv`: Top 10 largest absolute baseline errors.
- `problem_store_info.csv`: Summary statistics for selected inspection stores (`[292, 876, 909]`).

"""Evaluation metrics (MAE, RMSE, R2) and error analysis."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PROBLEM_STORES


def evaluate_recursive_predictions(results_recursive: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE, RMSE, and R2 for Baseline and Two-stage recursive predictions."""
    if results_recursive.empty:
        return pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])

    actual = results_recursive["ActualSales"]
    rows = []

    for prediction_column, model_name in [
        ("BaselinePrediction", "Baseline"),
        ("TwoStagePrediction", "Two-stage"),
    ]:
        predicted = results_recursive[prediction_column]
        rows.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(actual, predicted),
                "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
                "R2": r2_score(actual, predicted),
            }
        )

    return pd.DataFrame(rows)


def compute_error_details(results_recursive: pd.DataFrame) -> pd.DataFrame:
    """Add error, absolute error, APE, and calendar columns to recursive predictions."""
    errors_df = results_recursive.copy()

    errors_df["BaselineError"] = (
        errors_df["BaselinePrediction"] - errors_df["ActualSales"]
    )
    errors_df["TwoStageError"] = (
        errors_df["TwoStagePrediction"] - errors_df["ActualSales"]
    )

    errors_df["BaselineAbsError"] = errors_df["BaselineError"].abs()
    errors_df["TwoStageAbsError"] = errors_df["TwoStageError"].abs()

    errors_df["BaselineAPE"] = np.where(
        errors_df["ActualSales"] != 0,
        errors_df["BaselineAbsError"] / errors_df["ActualSales"] * 100,
        np.nan,
    )

    errors_df["Date"] = pd.to_datetime(errors_df["Date"])
    errors_df["DayOfWeek"] = errors_df["Date"].dt.dayofweek + 1
    errors_df["Month"] = errors_df["Date"].dt.month

    return errors_df


def build_error_analysis(
    errors_df: pd.DataFrame,
    full_df: pd.DataFrame,
    problem_stores: Optional[List[int]] = None,
) -> Dict[str, pd.DataFrame]:
    """Generate daily, weekday, store-level, comparison, and largest-error tables."""
    if problem_stores is None:
        problem_stores = PROBLEM_STORES

    largest_baseline_errors = (
        errors_df.sort_values("BaselineAbsError", ascending=False)[
            [
                "Date",
                "Store",
                "ActualSales",
                "BaselinePrediction",
                "BaselineError",
                "BaselineAbsError",
            ]
        ]
        .head(10)
        .reset_index(drop=True)
    )

    daily_errors = (
        errors_df.groupby("Date")
        .agg(
            MAE=("BaselineAbsError", "mean"),
            RMSE=("BaselineError", lambda x: np.sqrt(np.mean(x**2))),
            ActualSales=("ActualSales", "mean"),
            PredictedSales=("BaselinePrediction", "mean"),
        )
        .reset_index()
    )

    weekday_errors = (
        errors_df.groupby("DayOfWeek")
        .agg(
            MAE=("BaselineAbsError", "mean"),
            ActualSales=("ActualSales", "mean"),
            PredictedSales=("BaselinePrediction", "mean"),
            Rows=("ActualSales", "size"),
        )
        .reset_index()
    )

    comparison = pd.DataFrame(
        {
            "Model": ["Baseline", "Two-stage"],
            "MAE": [
                errors_df["BaselineAbsError"].mean(),
                errors_df["TwoStageAbsError"].mean(),
            ],
            "RMSE": [
                np.sqrt(np.mean(errors_df["BaselineError"] ** 2)),
                np.sqrt(np.mean(errors_df["TwoStageError"] ** 2)),
            ],
            "MeanError": [
                errors_df["BaselineError"].mean(),
                errors_df["TwoStageError"].mean(),
            ],
        }
    )

    store_errors = (
        errors_df.groupby("Store")
        .agg(
            MAE=("BaselineAbsError", "mean"),
            MeanActualSales=("ActualSales", "mean"),
            MeanPredictedSales=("BaselinePrediction", "mean"),
            MeanError=("BaselineError", "mean"),
            ValidationDays=("ActualSales", "size"),
        )
        .reset_index()
    )
    store_errors["RelativeMAE_%"] = (
        store_errors["MAE"] / store_errors["MeanActualSales"] * 100
    )

    store_agg = {
        col: (col, "first")
        for col in ["StoreType", "Assortment", "CompetitionDistance", "Promo2"]
        if col in full_df.columns
    }
    store_agg.update(
        {
            "MeanSales": ("Sales", "mean"),
            "MedianSales": ("Sales", "median"),
            "MaxSales": ("Sales", "max"),
        }
    )
    if "Customers" in full_df.columns:
        store_agg["MeanCustomers"] = ("Customers", "mean")

    problem_store_info = (
        full_df[full_df["Store"].isin(problem_stores)]
        .groupby("Store")
        .agg(**store_agg)
        .reset_index()
    )

    return {
        "largest_baseline_errors": largest_baseline_errors,
        "daily_errors": daily_errors,
        "weekday_errors": weekday_errors,
        "comparison": comparison,
        "store_errors": store_errors,
        "problem_store_info": problem_store_info,
    }


def print_evaluation_summary(
    metrics_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    analysis: Dict[str, pd.DataFrame],
) -> None:
    """Print evaluation metrics and key error analysis summaries to stdout."""
    if metrics_df.empty:
        print("No validation predictions were generated.")
        return

    for _, row in metrics_df.iterrows():
        print(f"\n{row['Model']} model")
        print(f"MAE:  {row['MAE']:.2f}")
        print(f"RMSE: {row['RMSE']:.2f}")
        print(f"R²:   {row['R2']:.4f}")

    print("\nValidation rows compared:", len(errors_df))
    print("\nModel Comparison:")
    print(analysis["comparison"].to_string(index=False))

    print("\nError by weekday (1 = Monday, 7 = Sunday):")
    print(analysis["weekday_errors"].to_string(index=False))

    print("\nWorst validation dates:")
    print(
        analysis["daily_errors"]
        .sort_values("MAE", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print("\nOverall store-level error statistics:")
    print(
        analysis["store_errors"][["MAE", "RelativeMAE_%", "MeanError"]]
        .describe()
        .round(2)
        .to_string()
    )


def save_evaluation_outputs(
    results_dir: Path,
    metrics_df: pd.DataFrame,
    results_recursive: pd.DataFrame,
    analysis: Dict[str, pd.DataFrame],
) -> None:
    """Persist evaluation metrics, predictions, and error analysis tables as CSVs."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(results_dir / "metrics_summary.csv", index=False)
    results_recursive.to_csv(results_dir / "recursive_predictions.csv", index=False)
    analysis["comparison"].to_csv(results_dir / "model_comparison.csv", index=False)
    analysis["daily_errors"].to_csv(results_dir / "daily_errors.csv", index=False)
    analysis["weekday_errors"].to_csv(results_dir / "weekday_errors.csv", index=False)
    analysis["store_errors"].to_csv(results_dir / "store_errors.csv", index=False)
    analysis["largest_baseline_errors"].to_csv(
        results_dir / "largest_baseline_errors.csv", index=False
    )
    analysis["problem_store_info"].to_csv(
        results_dir / "problem_store_info.csv", index=False
    )

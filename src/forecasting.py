"""History feature generation and recursive validation forecasting."""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURES_OPEN, MIN_HISTORY_DAYS
from src.training import TrainedForecastingModels


def initialize_store_history(train_df: pd.DataFrame) -> Dict[int, List[float]]:
    """Build per-store chronological Sales history lists from the training period."""
    train_history: Dict[int, List[float]] = {}
    for store_id, group in train_df.sort_values("Date").groupby("Store"):
        train_history[store_id] = group["Sales"].tolist()
    return train_history


def make_history_features(history: List[float]) -> Dict[str, float]:
    """Compute lag and rolling mean features from a store's sales history."""
    return {
        "SalesLag7": history[-7],
        "SalesLag14": history[-14],
        "SalesLag28": history[-28],
        "SalesRollingMean7": float(np.mean(history[-7:])),
        "SalesRollingMean30": float(np.mean(history[-30:])),
    }


def run_recursive_forecast(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    models: TrainedForecastingModels,
    min_history_days: int = MIN_HISTORY_DAYS,
) -> pd.DataFrame:
    """Run day-by-day recursive validation forecasting for baseline and two-stage models."""
    train_history = initialize_store_history(train_df)
    history_baseline = {
        store_id: values.copy() for store_id, values in train_history.items()
    }
    history_two_stage = {
        store_id: values.copy() for store_id, values in train_history.items()
    }

    validation_dates = sorted(valid_df["Date"].unique())
    print("Stores initialized:", len(train_history))
    print("Validation dates:", len(validation_dates))
    if validation_dates:
        print("First validation date:", validation_dates[0])
        print("Last validation date:", validation_dates[-1])

    validation_results = []

    for date in validation_dates:
        day_rows = valid_df[valid_df["Date"] == date].sort_values("Store")

        for _, row in day_rows.iterrows():
            store_id = row["Store"]

            if store_id not in history_baseline:
                continue

            hist_base = history_baseline[store_id]
            hist_two = history_two_stage[store_id]

            if row["Open"] != 1:
                hist_base.append(0.0)
                hist_two.append(0.0)
                continue

            if len(hist_base) < min_history_days or len(hist_two) < min_history_days:
                continue

            customer_input = pd.DataFrame(
                [row[FEATURES_OPEN].to_dict()],
                columns=FEATURES_OPEN,
            )
            predicted_customers = max(
                0.0,
                float(models.customer_model.predict(customer_input)[0]),
            )

            business_features = row[FEATURES_OPEN].to_dict()

            baseline_features = {
                **business_features,
                **make_history_features(hist_base),
                "Store": int(store_id),
            }
            two_stage_features = {
                **business_features,
                **make_history_features(hist_two),
                "Store": int(store_id),
                "PredictedCustomers": predicted_customers,
            }

            X_day_baseline = pd.DataFrame(
                [baseline_features],
                columns=models.baseline_columns,
            )
            X_day_two_stage = pd.DataFrame(
                [two_stage_features],
                columns=models.two_stage_columns,
            )

            X_base_processed = models.baseline_preprocessor.transform(X_day_baseline)
            X_two_processed = models.two_stage_preprocessor.transform(X_day_two_stage)

            baseline_prediction = max(
                0.0,
                float(models.baseline_model.predict(X_base_processed)[0]),
            )
            two_stage_prediction = max(
                0.0,
                float(models.two_stage_model.predict(X_two_processed)[0]),
            )

            validation_results.append(
                {
                    "Date": row["Date"],
                    "Store": store_id,
                    "ActualSales": row["Sales"],
                    "BaselinePrediction": baseline_prediction,
                    "TwoStagePrediction": two_stage_prediction,
                }
            )

            hist_base.append(baseline_prediction)
            hist_two.append(two_stage_prediction)

        print(
            f"Processed {pd.Timestamp(date).date()} "
            f"| Results: {len(validation_results):,}"
        )

    return pd.DataFrame(validation_results)

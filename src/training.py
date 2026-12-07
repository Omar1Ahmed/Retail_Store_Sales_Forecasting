"""Model training for the two-stage Customer and Sales forecasting pipeline."""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CUSTOMER_MODEL_PARAMS,
    FEATURES_OPEN,
    N_TIME_SERIES_SPLITS,
    SALES_NUMERIC_FEATURES,
    TWO_STAGE_NUMERIC_FEATURES,
)


@dataclass
class TrainedForecastingModels:
    """Container for fitted customer and sales models and preprocessors."""

    customer_model: RandomForestRegressor
    baseline_preprocessor: ColumnTransformer
    baseline_model: LinearRegression
    baseline_columns: List[str]
    two_stage_preprocessor: ColumnTransformer
    two_stage_model: LinearRegression
    two_stage_columns: List[str]
    sales_train_idx: pd.Index


def generate_customer_oof_predictions(
    train_open: pd.DataFrame,
    X_train_history: pd.DataFrame,
) -> pd.Series:
    """Generate chronological out-of-fold customer predictions via TimeSeriesSplit."""
    sales_train_idx = X_train_history.index
    customer_oof = pd.Series(np.nan, index=sales_train_idx, dtype=float)

    customer_train_dates = np.sort(
        train_open.loc[sales_train_idx, "Date"].unique()
    )
    tscv = TimeSeriesSplit(n_splits=N_TIME_SERIES_SPLITS)

    print("Customer OOF setup complete.")
    print("Training dates:", len(customer_train_dates))
    print("Rows eligible for Sales training:", len(sales_train_idx))

    for fold, (train_pos, oof_pos) in enumerate(
        tscv.split(customer_train_dates), start=1
    ):
        fold_train_dates = customer_train_dates[train_pos]
        fold_oof_dates = customer_train_dates[oof_pos]

        fold_customer_train = train_open[
            train_open["Date"].isin(fold_train_dates)
        ].dropna(subset=FEATURES_OPEN + ["Customers"])

        fold_oof_idx = sales_train_idx[
            train_open.loc[sales_train_idx, "Date"]
            .isin(fold_oof_dates)
            .to_numpy()
        ]

        X_fold_train = fold_customer_train[FEATURES_OPEN]
        y_fold_train = fold_customer_train["Customers"]
        X_fold_oof = train_open.loc[fold_oof_idx, FEATURES_OPEN]

        customer_fold_model = RandomForestRegressor(**CUSTOMER_MODEL_PARAMS)
        customer_fold_model.fit(X_fold_train, y_fold_train)

        customer_oof.loc[fold_oof_idx] = np.maximum(
            customer_fold_model.predict(X_fold_oof), 0
        )

        print(
            f"Fold {fold}/{N_TIME_SERIES_SPLITS} completed: "
            f"{len(fold_oof_idx):,} predictions",
            flush=True,
        )

    return customer_oof


def train_final_customer_model(train_open: pd.DataFrame) -> RandomForestRegressor:
    """Train the final Random Forest customer model on all open training rows."""
    customer_final_train = train_open.dropna(subset=FEATURES_OPEN + ["Customers"])
    customer_final_model = RandomForestRegressor(**CUSTOMER_MODEL_PARAMS)
    customer_final_model.fit(
        customer_final_train[FEATURES_OPEN],
        customer_final_train["Customers"],
    )
    print("Final Customer model trained.")
    return customer_final_model


def make_sales_preprocessor(numeric_features: List[str]) -> ColumnTransformer:
    """Build ColumnTransformer that standardizes numeric features and one-hot encodes Store."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("store", OneHotEncoder(handle_unknown="ignore"), ["Store"]),
        ],
        sparse_threshold=1.0,
    )


def train_sales_models(
    train_open: pd.DataFrame,
    X_train_history: pd.DataFrame,
    y_train_history: pd.Series,
    customer_oof: pd.Series,
    customer_final_model: RandomForestRegressor,
) -> TrainedForecastingModels:
    """Train baseline and two-stage LinearRegression sales models."""
    sales_train_idx = customer_oof.dropna().index
    print(f"Eligible Sales training rows: {len(sales_train_idx):,}")

    X_sales_baseline = X_train_history.loc[sales_train_idx].copy()
    X_sales_baseline["Store"] = train_open.loc[sales_train_idx, "Store"].astype(int)

    X_sales_two_stage = X_sales_baseline.copy()
    X_sales_two_stage["PredictedCustomers"] = customer_oof.loc[sales_train_idx]

    y_sales_train = y_train_history.loc[sales_train_idx].copy()

    sales_baseline_preprocessor = make_sales_preprocessor(SALES_NUMERIC_FEATURES)
    X_baseline_processed = sales_baseline_preprocessor.fit_transform(X_sales_baseline)
    sales_baseline_model = LinearRegression()
    sales_baseline_model.fit(X_baseline_processed, y_sales_train)

    sales_two_stage_preprocessor = make_sales_preprocessor(TWO_STAGE_NUMERIC_FEATURES)
    X_two_stage_processed = sales_two_stage_preprocessor.fit_transform(X_sales_two_stage)
    sales_two_stage_model = LinearRegression()
    sales_two_stage_model.fit(X_two_stage_processed, y_sales_train)

    print("Both Sales models trained.")
    print("Baseline training shape:", X_sales_baseline.shape)
    print("Two-stage training shape:", X_sales_two_stage.shape)
    print("Baseline encoded shape:", X_baseline_processed.shape)
    print("Two-stage encoded shape:", X_two_stage_processed.shape)

    return TrainedForecastingModels(
        customer_model=customer_final_model,
        baseline_preprocessor=sales_baseline_preprocessor,
        baseline_model=sales_baseline_model,
        baseline_columns=list(X_sales_baseline.columns),
        two_stage_preprocessor=sales_two_stage_preprocessor,
        two_stage_model=sales_two_stage_model,
        two_stage_columns=list(X_sales_two_stage.columns),
        sales_train_idx=sales_train_idx,
    )


def train_pipeline(
    train_open: pd.DataFrame,
    X_train_history: pd.DataFrame,
    y_train_history: pd.Series,
) -> TrainedForecastingModels:
    """Execute full model training: OOF customers, final customer model, and sales models."""
    customer_oof = generate_customer_oof_predictions(train_open, X_train_history)
    customer_final_model = train_final_customer_model(train_open)
    return train_sales_models(
        train_open=train_open,
        X_train_history=X_train_history,
        y_train_history=y_train_history,
        customer_oof=customer_oof,
        customer_final_model=customer_final_model,
    )

"""Feature engineering, lag/rolling features, and train/validation dataset preparation."""

from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_OPEN_HISTORY,
    PROMO_MONTH_MAP,
    VALIDATION_MONTHS,
)


def _is_promo2_active(row: pd.Series) -> int:
    """Determine whether Promo2 is active for a row's month."""
    if row["Promo2"] == 0:
        return 0
    if pd.isna(row["PromoInterval"]):
        return 0

    active_months = [
        PROMO_MONTH_MAP[month.strip()]
        for month in row["PromoInterval"].split(",")
    ]
    return int(row["Month"] in active_months)


def add_date_and_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar components, cyclic encodings, continuous trend, and Promo2Active."""
    df = df.copy()

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1

    df["MonthSin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df["Month"] / 12)

    df["DayOfWeekSin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["DayOfWeekCos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)

    df["DaysSinceStart"] = (df["Date"] - df["Date"].min()).dt.days
    df["Promo2Active"] = df.apply(_is_promo2_active, axis=1)
    df["CompetitionDistanceLog"] = np.log1p(df["CompetitionDistance"])

    return df


def add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by Store and Date and compute lag and rolling mean Sales features."""
    df = df.sort_values(["Store", "Date"]).copy()

    df["SalesLag7"] = df.groupby("Store")["Sales"].shift(7)
    df["SalesLag14"] = df.groupby("Store")["Sales"].shift(14)
    df["SalesLag28"] = df.groupby("Store")["Sales"].shift(28)

    df["SalesRollingMean7"] = df.groupby("Store")["Sales"].transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
    df["SalesRollingMean30"] = df.groupby("Store")["Sales"].transform(
        lambda x: x.shift(1).rolling(30).mean()
    )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps in the exact notebook sequence."""
    df = add_date_and_cyclic_features(df)
    df = add_historical_features(df)
    return df


def split_train_validation(
    df: pd.DataFrame,
    validation_months: int = VALIDATION_MONTHS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split dataset chronologically into train and validation DataFrames."""
    validation_start = df["Date"].max() - pd.DateOffset(months=validation_months)
    train_df = df[df["Date"] < validation_start].copy()
    valid_df = df[df["Date"] >= validation_start].copy()
    return train_df, valid_df, validation_start


def prepare_open_training_history(
    train_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Filter open training rows and drop rows with missing historical features."""
    train_open = train_df[train_df["Open"] == 1].copy()

    X_train_history = train_open[FEATURES_OPEN_HISTORY]
    y_train_history = train_open["Sales"]

    train_mask_history = X_train_history.notna().all(axis=1)
    X_train_history = X_train_history.loc[train_mask_history]
    y_train_history = y_train_history.loc[train_mask_history]

    return train_open, X_train_history, y_train_history

"""Preprocessing for competition, Promo2, and categorical features."""

import pandas as pd


def process_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing competition values and compute competition age indicators."""
    df = df.copy()

    df["CompetitionDistanceMissing"] = df["CompetitionDistance"].isna().astype(int)
    median_distance = df["CompetitionDistance"].median()
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(median_distance)

    df["CompetitionOpenSince"] = pd.to_datetime(
        df["CompetitionOpenSinceYear"].astype("Int64").astype(str)
        + "-"
        + df["CompetitionOpenSinceMonth"].astype("Int64").astype(str)
        + "-01",
        errors="coerce",
    )

    df.drop(columns="CompetitionAgeMonths", inplace=True, errors="ignore")
    df["CompetitionAgeMonths"] = (
        (df["Date"].dt.year - df["CompetitionOpenSince"].dt.year) * 12
        + (df["Date"].dt.month - df["CompetitionOpenSince"].dt.month)
    ).astype("Int64")

    df["CompetitionNotOpened"] = (
        df["CompetitionOpenSince"].notna() & (df["CompetitionAgeMonths"] < 0)
    ).astype(int)

    df["CompetitionAgeMissing"] = df["CompetitionAgeMonths"].isna().astype(int)
    df["CompetitionAgeMonths"] = df["CompetitionAgeMonths"].fillna(0)

    return df


def process_promo2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing Promo2 values and compute Promo2 start offset indicators."""
    df = df.copy()

    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0)
    df["PromoInterval"] = df["PromoInterval"].fillna("none")
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0)

    df["Promo2StartDate"] = pd.NaT
    mask = df["Promo2"] == 1

    df.loc[mask, "Promo2StartDate"] = pd.to_datetime(
        df.loc[mask, "Promo2SinceYear"].astype(int).astype(str)
        + "-W"
        + df.loc[mask, "Promo2SinceWeek"].astype(int).astype(str)
        + "-1",
        format="%G-W%V-%u",
        errors="coerce",
    )

    df["Promo2StartOffsetDays"] = (df["Date"] - df["Promo2StartDate"]).dt.days
    df["Promo2AgeMissing"] = df["Promo2StartOffsetDays"].isna().astype(int)
    df["Promo2StartOffsetDays"] = df["Promo2StartOffsetDays"].fillna(0)

    df["Promo2NotStarted"] = (
        (df["Promo2"] == 1) & (df["Promo2StartOffsetDays"] < 0)
    ).astype(int)

    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode StoreType, Assortment, and StateHoliday."""
    df = df.copy()

    df = pd.get_dummies(
        df,
        columns=["StoreType", "Assortment"],
        drop_first=True,
        dtype=int,
    )

    df["StateHoliday"] = df["StateHoliday"].astype(str)
    df = pd.get_dummies(
        df,
        columns=["StateHoliday"],
        drop_first=True,
        dtype=int,
    )

    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run all preprocessing steps in the exact notebook sequence."""
    df = process_competition_features(df)
    df = process_promo2_features(df)
    df = encode_categorical_features(df)
    return df

"""Data loading, merging, and initial date parsing."""

from pathlib import Path
from typing import Tuple, Union

import pandas as pd


def load_datasets(
    train_path: Union[str, Path],
    store_path: Union[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw training and store CSV datasets."""
    train_file = Path(train_path)
    store_file = Path(store_path)

    if not train_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found at: {train_file}. "
            "See data/raw/README.md for dataset download and placement instructions."
        )
    if not store_file.exists():
        raise FileNotFoundError(
            f"Store dataset not found at: {store_file}. "
            "See data/raw/README.md for dataset download and placement instructions."
        )

    train_df = pd.read_csv(train_file, low_memory=False)
    store_df = pd.read_csv(store_file)
    return train_df, store_df


def merge_datasets(train_df: pd.DataFrame, store_df: pd.DataFrame) -> pd.DataFrame:
    """Merge training and store datasets on Store and parse the Date column."""
    df = train_df.merge(store_df, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_and_merge_data(
    train_path: Union[str, Path],
    store_path: Union[str, Path],
) -> pd.DataFrame:
    """Load raw CSV files, merge them, and convert Date to datetime."""
    train_df, store_df = load_datasets(train_path=train_path, store_path=store_path)
    return merge_datasets(train_df=train_df, store_df=store_df)

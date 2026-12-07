"""Configuration constants, paths, and model hyperparameters."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = Path(os.environ.get("ROSSMANN_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
DEFAULT_TRAIN_PATH = Path(os.environ.get("ROSSMANN_TRAIN_PATH", DATA_RAW_DIR / "train.csv"))
DEFAULT_STORE_PATH = Path(os.environ.get("ROSSMANN_STORE_PATH", DATA_RAW_DIR / "store.csv"))
DEFAULT_RESULTS_DIR = Path(os.environ.get("ROSSMANN_RESULTS_DIR", PROJECT_ROOT / "results"))

RANDOM_STATE = 42
N_TIME_SERIES_SPLITS = 5
VALIDATION_MONTHS = 1
MIN_HISTORY_DAYS = 30

CUSTOMER_MODEL_PARAMS = {
    "n_estimators": 100,
    "max_depth": 25,
    "min_samples_leaf": 5,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

PROMO_MONTH_MAP = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sept": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

BASE_FEATURES = [
    "Open",
    "Promo",
    "SchoolHoliday",
    "CompetitionDistanceLog",
    "CompetitionDistanceMissing",
    "CompetitionAgeMonths",
    "CompetitionAgeMissing",
    "CompetitionNotOpened",
    "Promo2",
    "Promo2Active",
    "Promo2StartOffsetDays",
    "Promo2NotStarted",
    "DaysSinceStart",
    "MonthSin",
    "MonthCos",
    "DayOfWeekSin",
    "DayOfWeekCos",
    "StoreType_b",
    "StoreType_c",
    "StoreType_d",
    "Assortment_b",
    "Assortment_c",
    "StateHoliday_a",
    "StateHoliday_b",
    "StateHoliday_c",
]

FEATURES_OPEN = [feature for feature in BASE_FEATURES if feature != "Open"]

HISTORICAL_FEATURES = [
    "SalesLag7",
    "SalesLag14",
    "SalesLag28",
    "SalesRollingMean7",
    "SalesRollingMean30",
]

FEATURES_OPEN_HISTORY = FEATURES_OPEN + HISTORICAL_FEATURES
SALES_NUMERIC_FEATURES = FEATURES_OPEN_HISTORY
TWO_STAGE_NUMERIC_FEATURES = SALES_NUMERIC_FEATURES + ["PredictedCustomers"]

PROBLEM_STORES = [292, 876, 909]

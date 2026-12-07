"""Main execution pipeline for Retail Store Sales Forecasting."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from src.config import (
    DEFAULT_RESULTS_DIR,
    DEFAULT_STORE_PATH,
    DEFAULT_TRAIN_PATH,
)
from src.data_loader import load_and_merge_data
from src.evaluation import ( 
    build_error_analysis,
    compute_error_details,
    evaluate_recursive_predictions,
    print_evaluation_summary,
    save_evaluation_outputs,
)
from src.features import (
    engineer_features,
    prepare_open_training_history,
    split_train_validation,
)
from src.forecasting import run_recursive_forecast
from src.preprocessing import preprocess_data
from src.training import train_pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset and output paths."""
    parser = argparse.ArgumentParser(
        description="Run the Retail Store Sales Forecasting training and recursive validation pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing train.csv and store.csv (overrides default data/raw).",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=None,
        help="Explicit path to train.csv.",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=None,
        help="Explicit path to store.csv.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where evaluation CSVs will be saved.",
    )
    return parser.parse_args()


def resolve_paths(
    data_dir: Optional[Path],
    train_path: Optional[Path],
    store_path: Optional[Path],
) -> tuple[Path, Path]:
    """Resolve input CSV paths from CLI flags or configured defaults."""
    resolved_train = train_path or (
        data_dir / "train.csv" if data_dir is not None else DEFAULT_TRAIN_PATH
    )
    resolved_store = store_path or (
        data_dir / "store.csv" if data_dir is not None else DEFAULT_STORE_PATH
    )
    return resolved_train, resolved_store


def run_pipeline(
    train_path: Path,
    store_path: Path,
    results_dir: Path,
) -> None:
    """Execute the complete loading, preprocessing, training, forecasting, and evaluation pipeline."""
    print(f"Loading datasets from:\n  train: {train_path}\n  store: {store_path}")
    try:
        df = load_and_merge_data(train_path=train_path, store_path=store_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Download the required datasets by running `python download_data.py` "
            "from the project root, then run `python main.py` again.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None

    print("Preprocessing features...")
    df = preprocess_data(df)

    print("Engineering date, cyclic, and historical lag/rolling features...")
    df = engineer_features(df)

    train_df, valid_df, validation_start = split_train_validation(df)
    print(
        f"Chronological split at {validation_start.date()}: "
        f"train={len(train_df):,} rows, valid={len(valid_df):,} rows"
    )

    train_open, X_train_history, y_train_history = prepare_open_training_history(train_df)

    print("Training Customer Random Forest and Baseline/Two-Stage Sales models...")
    models = train_pipeline(
        train_open=train_open,
        X_train_history=X_train_history,
        y_train_history=y_train_history,
    )

    print("Running recursive validation forecasting...")
    results_recursive = run_recursive_forecast(
        train_df=train_df,
        valid_df=valid_df,
        models=models,
    )

    metrics_df = evaluate_recursive_predictions(results_recursive)
    if results_recursive.empty:
        print("No validation predictions were generated; skipping error analysis and file output.")
        return

    errors_df = compute_error_details(results_recursive)
    analysis = build_error_analysis(errors_df=errors_df, full_df=df)

    print_evaluation_summary(
        metrics_df=metrics_df,
        errors_df=errors_df,
        analysis=analysis,
    )

    save_evaluation_outputs(
        results_dir=results_dir,
        metrics_df=metrics_df,
        results_recursive=results_recursive,
        analysis=analysis,
    )
    print(f"\nSaved evaluation outputs to: {results_dir}")


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    train_path, store_path = resolve_paths(
        data_dir=args.data_dir,
        train_path=args.train_path,
        store_path=args.store_path,
    )
    run_pipeline(
        train_path=train_path,
        store_path=store_path,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()

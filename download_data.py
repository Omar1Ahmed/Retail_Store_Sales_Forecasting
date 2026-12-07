"""Download the Rossmann dataset files from Google Drive."""

import csv
import os
import sys
import tempfile
from pathlib import Path

import gdown
import requests

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Google Drive file IDs from the shared Rossmann dataset folder.
GOOGLE_DRIVE_FILE_IDS = {
    "train.csv": "15cK9UZtY99m1jw_sUq4iUy77N113qmXe",
    "test.csv": "1d2Sl8NPyw1W8-fgUEvR7T1wUUp4uOdFQ",
    "store.csv": "1DSCmWlKIi_yDfYNp4I88aoiHzts6ICFG",
}

DATASET_SPECS = {
    "train.csv": {
        "columns": [
            "Store", "DayOfWeek", "Date", "Sales", "Customers",
            "Open", "Promo", "StateHoliday", "SchoolHoliday",
        ],
        "rows": 1_017_209,
    },
    "test.csv": {
        "columns": [
            "Id", "Store", "DayOfWeek", "Date", "Open",
            "Promo", "StateHoliday", "SchoolHoliday",
        ],
        "rows": 41_088,
    },
    "store.csv": {
        "columns": [
            "Store", "StoreType", "Assortment", "CompetitionDistance",
            "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
            "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval",
        ],
        "rows": 1_115,
    },
}


def validate_csv(path: Path, columns: list[str], expected_rows: int) -> str | None:
    """Return a validation error, or None when the expected CSV is complete."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return "file is missing or empty"

        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.reader(csv_file, strict=True)
            header = next(reader, None)
            if header != columns:
                return "CSV header does not match the expected dataset"

            row_count = 0
            for row in reader:
                if len(row) != len(columns):
                    return f"row {row_count + 2} has an unexpected number of columns"
                row_count += 1
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return f"could not read CSV: {exc}"

    if row_count != expected_rows:
        return f"expected {expected_rows} data rows, found {row_count}"
    return None


def download_dataset(name: str, file_id: str, data_dir: Path) -> str | None:
    """Download and validate one file, returning an error message on failure."""
    spec = DATASET_SPECS[name]
    target = data_dir / name

    existing_error = validate_csv(target, spec["columns"], spec["rows"])
    if existing_error is None:
        print(f"[skip] {name} already exists and is valid.")
        return None
    if target.exists():
        print(f"[invalid] {name}: {existing_error}; attempting to download a replacement.")

    if not file_id.strip() or file_id.strip().startswith("PASTE_"):
        return (
            f"{name}: Google Drive file ID is not configured. Replace its placeholder "
            "in GOOGLE_DRIVE_FILE_IDS in download_data.py."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{name}.", suffix=".download", dir=data_dir
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        try:
            downloaded_path = gdown.download(
                id=file_id,
                output=str(temporary_path),
                quiet=False,
            )
        except (
            gdown.exceptions.FileURLRetrievalError,
            requests.exceptions.RequestException,
            OSError,
        ) as exc:
            return f"{name}: Google Drive download failed: {exc}"

        if not downloaded_path:
            return f"{name}: Google Drive did not return a downloaded file."

        validation_error = validate_csv(
            temporary_path, spec["columns"], spec["rows"]
        )
        if validation_error is not None:
            return f"{name}: downloaded file is invalid: {validation_error}"

        os.replace(temporary_path, target)
        print(f"[downloaded] {name} saved to {target}.")
        return None
    except OSError as exc:
        return f"{name}: could not save the downloaded file: {exc}"
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    failures = []
    for name, file_id in GOOGLE_DRIVE_FILE_IDS.items():
        error = download_dataset(name, file_id, DATA_DIR)
        if error is not None:
            print(f"[error] {error}", file=sys.stderr)
            failures.append(name)

    if failures:
        print(
            "Dataset setup failed for: " + ", ".join(failures),
            file=sys.stderr,
        )
        return 1

    print(f"All required datasets are ready in {DATA_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

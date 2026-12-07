# Raw Datasets

`download_data.py` downloads and validates `train.csv`, `test.csv`, and
`store.csv` into this directory. Their Google Drive file IDs are configured in
the `GOOGLE_DRIVE_FILE_IDS` section near the top of that script.

From the project root, download the datasets with:

```bash
python download_data.py
```

The forecasting pipeline reads `train.csv` and `store.csv` by default.
`test.csv` is also downloaded for completeness but is not currently used by the
pipeline. If either required pipeline file is missing, `python main.py` will
display the missing file and ask you to run `python download_data.py`.
Dataset CSVs are excluded from Git.

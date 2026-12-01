"""Data loading and data-quality cleaning.

`load_raw_dataset` returns the UCI file exactly as published.
`clean_dataset` applies the only row-level cleaning decisions made *before* the
train/test split (type fixes and exact-duplicate removal). These operations do
not learn any statistic from the data, so performing them before splitting does
not cause data leakage.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from . import config


def download_dataset(destination=config.DATA_PATH) -> None:
    """Download the official CSV from the UCI repository (dataset id 468)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(config.UCI_ZIP_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    with archive.open("online_shoppers_intention.csv") as source:
        destination.write_bytes(source.read())


def load_raw_dataset(path=config.DATA_PATH) -> pd.DataFrame:
    """Load the original dataset, downloading it from UCI on first use."""
    if not path.exists():
        print(f"Dataset not found locally - downloading from {config.UCI_ZIP_URL}")
        download_dataset(path)
    return pd.read_csv(path)


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply type fixes and remove exact duplicate records.

    Returns the cleaned frame and a small report describing what changed,
    which is reused in the notebook and the report.
    """
    df = raw.copy()

    # 1) Boolean columns -> 0/1 integers (required by every estimator)
    df["Weekend"] = df["Weekend"].astype(int)
    df[config.TARGET] = df[config.TARGET].astype(int)

    # 2) Harmonise the month label: the raw file uses "June" but 3-letter
    #    abbreviations for every other month.
    df["Month"] = df["Month"].replace({"June": "Jun"})

    # 3) Exact duplicates. In this dataset every duplicate is a one-page,
    #    zero-duration bounce session without a purchase. Keeping them would
    #    let identical rows appear in both the training and the test set,
    #    which inflates test scores, so they are removed before splitting.
    n_before = len(df)
    duplicated_mask = df.duplicated(keep="first")
    duplicate_targets = df.loc[duplicated_mask, config.TARGET].value_counts().to_dict()
    df = df.loc[~duplicated_mask].reset_index(drop=True)

    report = {
        "rows_raw": n_before,
        "columns_raw": raw.shape[1],
        "missing_values": int(raw.isna().sum().sum()),
        "duplicates_removed": int(duplicated_mask.sum()),
        "duplicate_target_counts": duplicate_targets,
        "rows_clean": len(df),
        "positive_rate_raw": float(raw[config.TARGET].mean()),
        "positive_rate_clean": float(df[config.TARGET].mean()),
    }
    return df, report


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the input matrix X (17 raw features) from the target y."""
    X = df[config.RAW_FEATURES].copy()
    y = df[config.TARGET].astype(int).copy()
    return X, y

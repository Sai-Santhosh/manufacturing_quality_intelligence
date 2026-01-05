from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BoschPaths:
    date_csv: Path
    numeric_csv: Path


def read_columns(csv_path: Path) -> List[str]:
    """Read column names without loading data."""
    return list(pd.read_csv(csv_path, nrows=0).columns)


def split_selected_features(
    selected: List[str],
    date_columns: List[str],
    numeric_columns: List[str],
) -> Tuple[List[str], List[str]]:
    date_set = set(date_columns)
    num_set = set(numeric_columns)
    date_feats = [c for c in selected if c in date_set]
    num_feats = [c for c in selected if c in num_set and c not in ("Response",)]
    return date_feats, num_feats


def stream_sample_for_feature_selection(
    paths: BoschPaths,
    chunksize: int,
    sample_frac: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create a sampled training set for fast feature selection.

    Reads date + numeric in aligned chunks, samples rows per chunk, then concatenates.
    This avoids loading the full dataset into memory.
    """
    date_iter = pd.read_csv(
        paths.date_csv,
        chunksize=chunksize,
        low_memory=False,
    )
    num_iter = pd.read_csv(
        paths.numeric_csv,
        chunksize=chunksize,
        low_memory=False,
    )

    xs = []
    ys = []
    for dchunk, nchunk in zip(date_iter, num_iter):
        if "Id" not in dchunk.columns or "Id" not in nchunk.columns:
            raise ValueError("Expected 'Id' column in both date and numeric CSVs")

        # Keep response if present in numeric.
        if "Response" not in nchunk.columns:
            raise ValueError("Expected 'Response' column in numeric training CSV")

        # Align on Id
        dchunk = dchunk.set_index("Id")
        ychunk = nchunk.set_index("Id")["Response"]
        xnum = nchunk.set_index("Id").drop(columns=["Response"], errors="ignore")

        x = pd.concat([dchunk, xnum], axis=1)

        if sample_frac < 1.0:
            x = x.sample(frac=sample_frac, random_state=random_state)

        xs.append(x)
        ys.append(ychunk.loc[x.index])

    X = pd.concat(xs, axis=0)
    y = pd.concat(ys, axis=0).astype(int)
    return X, y


def load_selected_matrix(
    paths: BoschPaths,
    date_features: List[str],
    numeric_features: List[str],
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the full training matrix for selected features."""
    date_usecols = ["Id"] + date_features
    num_usecols = ["Id", "Response"] + numeric_features

    ddf = pd.read_csv(paths.date_csv, usecols=date_usecols, low_memory=False)
    ndf = pd.read_csv(paths.numeric_csv, usecols=num_usecols, low_memory=False)

    ddf = ddf.set_index("Id")
    y = ndf.set_index("Id")["Response"].astype(int)
    xnum = ndf.set_index("Id").drop(columns=["Response"], errors="ignore")

    X = pd.concat([ddf, xnum], axis=1)

    # Basic hygiene: cast to float32 where possible
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float32)
    return X, y


def load_test_matrix(
    date_csv: Path,
    numeric_csv: Path,
    date_features: List[str],
    numeric_features: List[str],
) -> pd.DataFrame:
    date_usecols = ["Id"] + date_features
    num_usecols = ["Id"] + numeric_features

    ddf = pd.read_csv(date_csv, usecols=date_usecols, low_memory=False).set_index("Id")
    ndf = pd.read_csv(numeric_csv, usecols=num_usecols, low_memory=False).set_index("Id")

    X = pd.concat([ddf, ndf], axis=1)
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float32)
    return X

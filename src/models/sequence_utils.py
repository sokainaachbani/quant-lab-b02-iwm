"""
D05 - Sequence construction for LSTM / GRU
B02 - IWM

A sequence for decision date t contains the feature rows of the L
trading days ending at t: [t-L+1, ..., t]. Every row is computed with
information available at its own close, so the window never contains
information posterior to the close of t.

The feature panel is rebuilt with src/features.py on the chronological
econometric splits. This recovers the decision dates excluded from
ml_splits at the split boundaries (2022-12-30 and 2024-12-31, whose
target belongs to the next split). They are used as context only:
the panel never contains the Target column.

By default the panel is built from Train and Validation only; Test is
not read.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from src import features as fe


SEQUENCE_LENGTHS = (10, 20, 30)


@lru_cache(maxsize=4)
def _cached_panel(splits):
    datasets = [
        fe.load_split(fe.SPLITS[name], name)
        for name in splits
    ]

    data = pd.concat(datasets, ignore_index=True)
    data = data.sort_values("Date").reset_index(drop=True)

    previous_max = None
    for name in splits:
        subset = data[data["Split"] == name]
        if previous_max is not None and subset["Date"].min() <= previous_max:
            raise ValueError(f"Chevauchement temporel avant {name}.")
        previous_max = subset["Date"].max()

    featured = fe.create_features(data)
    feature_cols = fe.get_feature_columns()

    panel = featured.set_index("Date")[feature_cols]

    return panel


def build_feature_panel(splits=("train", "validation")):
    """
    Contiguous panel (indexed by Date) of the 30 features known at each
    close. Contains no target information.
    """

    if "test" in splits and splits != ("train", "validation", "test"):
        raise ValueError("Test ne peut être inclus qu'après Train et Validation.")

    return _cached_panel(tuple(splits)).copy()


def make_windows(panel_values, panel_index, decision_dates, sequence_length):
    """
    Build windows of shape (n, L, n_features) ending at each decision date.

    Returns (windows, valid_mask). A window is invalid when it requires
    rows before the start of the panel or contains missing features
    (warm-up period of the rolling indicators).
    """

    positions = panel_index.get_indexer(pd.DatetimeIndex(decision_dates))

    if (positions < 0).any():
        missing = pd.DatetimeIndex(decision_dates)[positions < 0]
        raise KeyError(f"Dates absentes du panel : {list(missing[:5])}")

    n_features = panel_values.shape[1]
    windows = np.full(
        (len(positions), sequence_length, n_features),
        np.nan,
        dtype=np.float32,
    )

    for i, end in enumerate(positions):
        start = end - sequence_length + 1
        if start < 0:
            continue
        windows[i] = panel_values[start:end + 1]

    valid = np.isfinite(windows).all(axis=(1, 2))

    return windows, valid

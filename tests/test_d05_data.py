"""Temporal integrity of the D05 datasets (no leakage, split dates)."""

import numpy as np
import pandas as pd
import pytest

from src import features as fe
from src.ml_common import FEATURES_DIR, load_features, load_xy


EXPECTED_YEARS = {
    "train": (2018, 2022, 1237),
    "validation": (2023, 2024, 501),
    "test": (2025, 2026, 458),
}


def _dates(split):
    return pd.read_csv(
        FEATURES_DIR / f"{split}_features.csv",
        usecols=["Date", "Target_Date", "Split"],
        parse_dates=["Date", "Target_Date"],
    )


@pytest.mark.parametrize("split", list(EXPECTED_YEARS))
def test_split_periods_and_sizes(split):
    first_year, last_year, n_obs = EXPECTED_YEARS[split]
    df = _dates(split)

    assert len(df) == n_obs
    assert (df["Split"] == split).all()
    assert df["Date"].dt.year.between(first_year, last_year).all()
    assert df["Target_Date"].dt.year.between(first_year, last_year).all()
    assert df["Date"].is_monotonic_increasing
    assert not df["Date"].duplicated().any()


def test_splits_do_not_overlap_including_targets():
    train, val, test = (_dates(s) for s in ("train", "validation", "test"))

    assert train["Target_Date"].max() < val["Date"].min()
    assert val["Target_Date"].max() < test["Date"].min()


def test_target_is_next_session_return():
    for split in ("train", "validation"):
        df = load_features(split)
        assert (df["Target_Date"] > df["Date"]).all()

        consecutive = df["Target_Date"].iloc[:-1].to_numpy() == df["Date"].iloc[1:].to_numpy()
        np.testing.assert_allclose(
            df["Target"].iloc[:-1].to_numpy()[consecutive],
            df["IWM_Return_Current"].iloc[1:].to_numpy()[consecutive],
            atol=1e-12,
        )
        assert consecutive.mean() > 0.99


def test_test_split_is_protected():
    with pytest.raises(PermissionError):
        load_xy("test")


def test_features_are_causal():
    """Features at date d must not change when data after d is removed."""

    data = pd.concat(
        [fe.load_split(fe.SPLITS[s], s) for s in ("train", "validation")],
        ignore_index=True,
    ).sort_values("Date").reset_index(drop=True)

    full = fe.create_features(data).set_index("Date")
    cols = fe.get_feature_columns()

    for cutoff in ["2020-03-16", "2022-12-29", "2023-01-03", "2024-06-28"]:
        truncated = fe.create_features(
            data[data["Date"] <= cutoff]
        ).set_index("Date")
        pd.testing.assert_series_equal(
            truncated.loc[cutoff, cols], full.loc[cutoff, cols],
            check_exact=False, atol=1e-15,
        )


def test_feature_columns_are_consistent(train_xy, validation_xy):
    X_train, _, _ = train_xy
    X_val, _, _ = validation_xy

    assert list(X_train.columns) == list(X_val.columns) == fe.get_feature_columns()
    assert X_train.shape[1] == 30
    assert "Target" not in X_train.columns

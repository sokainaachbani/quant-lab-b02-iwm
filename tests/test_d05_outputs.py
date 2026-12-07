"""Consistency of the benchmark artifacts (dates, metrics, frozen models)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.ml_common import ROOT, calculate_metrics


COMPARISON = ROOT / "results/ml/comparison"
MANIFEST = ROOT / "models/optimized/frozen_models_manifest.json"

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists(), reason="Benchmark D05 not run yet"
)


@pytest.fixture(scope="module")
def aligned():
    return pd.read_csv(
        COMPARISON / "validation_predictions_aligned.csv",
        parse_dates=["Date", "Target_Date"],
    )


def test_aligned_predictions_cover_validation_dates_only(aligned, validation_xy):
    _, y_val, meta_val = validation_xy

    assert aligned["Target_Date"].equals(meta_val["Target_Date"])
    assert aligned["Target_Date"].min() == pd.Timestamp("2023-01-04")
    assert aligned["Target_Date"].max() == pd.Timestamp("2024-12-31")
    np.testing.assert_allclose(aligned["Actual_Return"], y_val.to_numpy())
    assert aligned.drop(columns=["Date", "Target_Date"]).notna().all().all()


def test_every_prediction_file_has_the_same_dates(aligned):
    files = list((ROOT / "results/ml/optimized/predictions").glob("*.csv"))
    files += list((ROOT / "results/ml/baseline/predictions").glob("*.csv"))
    assert len(files) == 22

    for path in files:
        df = pd.read_csv(path, parse_dates=["Date", "Target_Date"])
        assert df["Target_Date"].equals(aligned["Target_Date"]), path.name
        assert (df["Target_Date"] > df["Date"]).all()


def test_ranking_metrics_are_recomputable(aligned):
    ranking = pd.read_csv(COMPARISON / "ranking_validation.csv")
    optimized = pd.read_csv(ROOT / "results/ml/optimized/optimized_benchmark_validation.csv")

    for _, row in optimized.iterrows():
        metrics = calculate_metrics(
            aligned["Actual_Return"], aligned[f"{row['Model_Key']}__optimized"]
        )
        ranked = ranking[ranking["Model"] == row["Model"]].iloc[0]
        assert ranked["MAE"] == pytest.approx(metrics["MAE"], abs=1e-15)
        assert ranked["RMSE"] == pytest.approx(metrics["RMSE"], abs=1e-15)
        assert ranked["Directional_Accuracy"] == pytest.approx(metrics["Directional_Accuracy"])

    assert ranking["MAE"].is_monotonic_increasing


def test_gain_formula():
    comparison = pd.read_csv(COMPARISON / "initial_vs_optimized.csv")
    expected = (
        (comparison["MAE_Default"] - comparison["MAE_Optimized"])
        / comparison["MAE_Default"] * 100
    )
    np.testing.assert_allclose(comparison["Gain_vs_Default_%"], expected)


def test_frozen_models_match_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert manifest["test_used"] is False
    assert manifest["seed"] == 42
    assert len(manifest["models"]) == 11

    for key, entry in manifest["models"].items():
        path = ROOT / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], key


def test_historical_models_are_preserved():
    manifest = json.loads(
        (ROOT / "models/initial/initial_models_manifest.json").read_text(encoding="utf-8")
    )

    for entry in manifest.values():
        original = (ROOT / entry["original"]).read_bytes()
        assert hashlib.sha256(original).hexdigest() == entry["sha256"]
        assert (ROOT / entry["copy"]).read_bytes() == original

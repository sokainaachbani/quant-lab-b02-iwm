"""Chronological CV, fold-wise scaling and reproduction of historical results."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml_common import ROOT
from src.models.registry import MODEL_SPECS
from src.optimization.cross_validation import cross_validate, time_series_folds


class SpySpec:
    """Wraps a real spec and keeps every model built during the CV."""

    def __init__(self, spec):
        self.spec = spec
        self.key = spec.key
        self.is_torch = spec.is_torch
        self.built = []

    def build(self, params, seed=42):
        model = self.spec.build(params, seed=seed)
        self.built.append(model)
        return model


def test_time_series_folds_are_chronological(train_xy):
    X, _, _ = train_xy
    folds = time_series_folds(len(X), 5)

    assert len(folds) == 5
    for train_idx, eval_idx in folds:
        assert train_idx.max() < eval_idx.min()
        assert np.array_equal(train_idx, np.arange(train_idx.max() + 1))
        assert X.index[train_idx].max() < X.index[eval_idx].min()

    eval_blocks = np.concatenate([e for _, e in folds])
    assert len(np.unique(eval_blocks)) == len(eval_blocks)


def test_pipeline_scaler_is_fitted_on_fold_train_only(train_xy):
    X, y, _ = train_xy
    spy = SpySpec(MODEL_SPECS["ridge"])

    cross_validate(spy, {"alpha": 1.0}, X, y, n_splits=5)

    for model, (train_idx, eval_idx) in zip(spy.built, time_series_folds(len(X), 5)):
        scaler = model.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, X.iloc[train_idx].mean().to_numpy())
        assert scaler.n_samples_seen_ == len(train_idx)
        assert not np.allclose(scaler.mean_, X.iloc[: eval_idx.max() + 1].mean().to_numpy())


def test_torch_scaler_is_fitted_on_fold_train_only(train_xy):
    X, y, _ = train_xy
    spec = MODEL_SPECS["mlp"]
    train_idx, _ = time_series_folds(len(X), 5)[1]

    model = spec.build(spec.default_params)
    model.max_epochs, model.patience = 3, 2
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    np.testing.assert_allclose(model.x_mean_, X.iloc[train_idx].mean().to_numpy())
    np.testing.assert_allclose(model.y_mean_, y.iloc[train_idx].mean())


def test_pipeline_reproduces_ml_ready_scaler(train_xy):
    X, _, _ = train_xy
    historical = joblib.load(ROOT / "data/processed/ml_ready/standard_scaler.joblib")
    model = MODEL_SPECS["ridge"].build({"alpha": 1.0})
    model.fit(X, np.zeros(len(X)))

    np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, historical.mean_)
    np.testing.assert_allclose(model.named_steps["standardscaler"].scale_, historical.scale_)


@pytest.mark.parametrize(
    "key, file",
    [
        ("ridge", "results/ml/ridge/ridge_validation_predictions.csv"),
        ("random_forest", "results/ml/random_forest/rf_validation_predictions.csv"),
    ],
)
def test_benchmark_reproduces_historical_predictions(key, file, train_xy, validation_xy):
    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy
    spec = MODEL_SPECS[key]

    model = spec.build(spec.historical_params)
    model.fit(X_train, y_train)

    historical = pd.read_csv(ROOT / file)
    np.testing.assert_allclose(model.predict(X_val), historical["Predicted_Return"], atol=1e-12)

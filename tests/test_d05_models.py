"""Registry, metrics, reproducibility, persistence."""

import joblib
import numpy as np
import pytest

from src.ml_common import calculate_metrics, position_changes
from src.models.registry import MODEL_SPECS, OPTIMIZABLE_KEYS
from src.models.torch_models import _TorchRegressorBase


def test_registry_contains_the_11_models():
    families = [spec.family for spec in MODEL_SPECS.values()]

    assert len(MODEL_SPECS) == 11
    assert families.count("Linear") == 4
    assert families.count("Machine Learning") == 4
    assert families.count("Deep Learning") == 3
    assert "ols" not in OPTIMIZABLE_KEYS
    assert len(OPTIMIZABLE_KEYS) == 10


def test_metrics_exact_values():
    y_true = np.array([0.01, -0.02, 0.03, -0.01])
    y_pred = np.array([0.02, -0.01, -0.01, 0.01])

    m = calculate_metrics(y_true, y_pred)

    assert m["MAE"] == pytest.approx(np.mean([0.01, 0.01, 0.04, 0.02]))
    assert m["RMSE"] == pytest.approx(np.sqrt(np.mean([1e-4, 1e-4, 16e-4, 4e-4])))
    assert m["Directional_Accuracy"] == pytest.approx(50.0)
    ss_res = 22e-4
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    assert m["R2"] == pytest.approx(1 - ss_res / ss_tot)
    assert m["Pct_Positive_Predictions"] == pytest.approx(50.0)
    assert m["Position_Changes"] == 2


def test_metrics_zero_forecast_has_no_direction():
    m = calculate_metrics(np.array([0.01, -0.01]), np.zeros(2))
    assert np.isnan(m["Directional_Accuracy"])
    assert position_changes([0.1, 0.2, -0.1, -0.2, 0.3]) == 2


def test_metrics_match_historical_mlp_report():
    import pandas as pd
    from src.ml_common import ROOT

    df = pd.read_csv(ROOT / "results/ml/mlp/mlp_validation_predictions.csv")
    m = calculate_metrics(df["Actual_Return"], df["Predicted_Return"])

    assert m["MAE"] == pytest.approx(0.009978, abs=5e-7)
    assert m["RMSE"] == pytest.approx(0.012820, abs=5e-7)
    assert m["Directional_Accuracy"] == pytest.approx(53.29, abs=0.01)


@pytest.mark.parametrize("key", ["mlp", "lstm", "gru"])
def test_torch_models_are_reproducible(key, train_xy, validation_xy, panel):
    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy
    spec = MODEL_SPECS[key]

    predictions = []
    for _ in range(2):
        model = spec.build(spec.default_params, seed=42)
        if spec.is_sequence:
            model._panel = panel
        model.max_epochs, model.patience = 3, 2
        model.fit(X_train, y_train)
        predictions.append(model.predict(X_val))

    np.testing.assert_array_equal(predictions[0], predictions[1])


@pytest.mark.parametrize("key", ["random_forest", "xgboost", "gradient_boosting"])
def test_sklearn_models_are_reproducible(key, train_xy, validation_xy):
    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy
    spec = MODEL_SPECS[key]

    p1 = spec.build(spec.default_params, seed=42).fit(X_train, y_train).predict(X_val)
    p2 = spec.build(spec.default_params, seed=42).fit(X_train, y_train).predict(X_val)

    # Random Forest averages trees in parallel (n_jobs=-1): the summation
    # order can differ in the last bits.
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-15)


@pytest.mark.parametrize("key", ["mlp", "gru"])
def test_torch_save_and_load(key, tmp_path, train_xy, validation_xy, panel):
    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy
    spec = MODEL_SPECS[key]

    model = spec.build(spec.default_params)
    if spec.is_sequence:
        model._panel = panel
    model.fit(X_train, y_train, n_epochs=2)

    path = tmp_path / f"{key}.pt"
    model.save(path)
    reloaded = _TorchRegressorBase.load(path)
    if spec.is_sequence:
        reloaded._panel = panel

    np.testing.assert_allclose(reloaded.predict(X_val), model.predict(X_val), atol=1e-10)
    assert reloaded.n_params_ == model.n_params_


def test_sklearn_save_and_load(tmp_path, train_xy, validation_xy):
    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy

    model = MODEL_SPECS["elastic_net"].build({"alpha": 1e-4, "l1_ratio": 0.5})
    model.fit(X_train, y_train)
    joblib.dump(model, tmp_path / "en.joblib")

    np.testing.assert_array_equal(
        joblib.load(tmp_path / "en.joblib").predict(X_val), model.predict(X_val)
    )

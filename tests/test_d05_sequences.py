"""LSTM / GRU sequences: chronology, boundaries, causality."""

import numpy as np
import pandas as pd
import pytest

from src.models.sequence_utils import make_windows
from src.models.torch_models import TorchSequenceRegressor


def test_panel_matches_ml_splits(panel, train_xy, validation_xy):
    for X, _, _ in (train_xy, validation_xy):
        np.testing.assert_allclose(
            panel.loc[X.index, X.columns].to_numpy(), X.to_numpy(), atol=1e-12
        )

    assert "Target" not in panel.columns
    assert panel.index.max() <= pd.Timestamp("2024-12-31")
    assert panel.index.is_monotonic_increasing


def test_panel_recovers_boundary_days(panel, train_xy, validation_xy):
    X_train, _, _ = train_xy
    X_val, _, _ = validation_xy

    boundary = pd.Timestamp("2022-12-30")
    assert boundary not in X_train.index and boundary not in X_val.index
    assert boundary in panel.index
    assert panel.loc[boundary].notna().all()


@pytest.mark.parametrize("length", [10, 20, 30])
def test_windows_end_at_decision_date(panel, validation_xy, length):
    X_val, _, _ = validation_xy
    values = panel.to_numpy(dtype=np.float32)

    windows, valid = make_windows(values, panel.index, X_val.index, length)

    assert windows.shape == (len(X_val), length, 30)
    assert valid.all()
    np.testing.assert_allclose(windows[:, -1, :], X_val.to_numpy(dtype=np.float32))

    first = panel.index.get_loc(X_val.index[0])
    expected_dates = panel.index[first - length + 1: first + 1]
    assert expected_dates[-1] == X_val.index[0]
    assert expected_dates.is_monotonic_increasing
    np.testing.assert_allclose(windows[0], values[first - length + 1: first + 1])


def test_windows_without_history_are_invalid(panel, train_xy):
    X_train, _, _ = train_xy
    _, valid = make_windows(panel.to_numpy(np.float32), panel.index, X_train.index[:40], 30)

    assert not valid[:29].all()
    assert valid[-1]


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_sequence_prediction_ignores_future_rows(panel, train_xy, validation_xy, cell):
    """Changing the panel after date t must not change the prediction at t."""

    X_train, y_train, _ = train_xy
    X_val, _, _ = validation_xy
    params = {"sequence_length": 10, "hidden_size": 8, "num_layers": 1,
              "dropout": 0.0, "learning_rate": 1e-3, "batch_size": 64}

    model = TorchSequenceRegressor(cell, params, panel=panel.copy(), max_epochs=2, patience=1)
    model.fit(X_train, y_train)
    reference = model.predict(X_val.iloc[:50])

    cutoff = X_val.index[20]
    perturbed = panel.copy()
    perturbed.loc[perturbed.index > cutoff] *= -5.0
    model._panel = perturbed
    perturbed_pred = model.predict(X_val.iloc[:50])

    np.testing.assert_allclose(perturbed_pred[:21], reference[:21], atol=1e-7)
    assert not np.allclose(perturbed_pred[21:], reference[21:])


def test_sequence_training_uses_only_training_targets(panel, train_xy):
    X_train, y_train, _ = train_xy
    params = {"sequence_length": 30, "hidden_size": 8, "num_layers": 1,
              "dropout": 0.0, "learning_rate": 1e-3, "batch_size": 64}

    model = TorchSequenceRegressor("lstm", params, panel=panel, max_epochs=1, patience=1)
    model.fit(X_train, y_train, n_epochs=1)

    _, valid = make_windows(panel.to_numpy(np.float32), panel.index, X_train.index, 30)
    assert model.training_info_["n_training_samples"] == int(valid.sum())
    np.testing.assert_allclose(model.y_mean_, y_train.to_numpy()[valid].mean())

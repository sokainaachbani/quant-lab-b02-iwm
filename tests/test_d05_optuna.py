"""Optuna objectives, pruning, SQLite persistence and the 30-trial budget."""

import json

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.trial import TrialState

from src.models.registry import MODEL_SPECS, OPTIMIZABLE_KEYS
from src.optimization import config
from src.optimization.objectives import make_objective
from src.optimization.study_manager import (
    FoldMedianPruner,
    count_states,
    export_studies,
    load_or_create_study,
    make_pruner,
    run_study,
)


optuna.logging.set_verbosity(optuna.logging.WARNING)


class DummyTorchModel:
    """Fast stand-in for a DL model: constant forecast offset by lr."""

    def __init__(self, params):
        self.offset = params["learning_rate"] * 2.0

    def fit(self, X, y, n_epochs=None):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean + self.offset)

    best_epoch_ = 7
    n_params_ = 123


class DummyTorchSpec:
    key = "mlp"
    name = "Dummy MLP"
    is_torch = True
    is_sequence = False

    def build(self, params, seed=42):
        return DummyTorchModel(params)


def test_configuration_matches_protocol():
    assert config.N_TRIALS == 30
    assert config.N_SPLITS == 5
    assert config.SEED == 42
    assert config.N_STARTUP_TRIALS == 10
    assert config.DIRECTION == "minimize"
    assert config.STORAGE_URL.startswith("sqlite:///")
    assert set(config.SEARCH_SPACES) == set(OPTIMIZABLE_KEYS)
    assert config.SEARCH_SPACES["lstm"]["sequence_length"][1] == [10, 20, 30]


def test_objective_returns_mean_fold_mae(train_xy):
    X, y, _ = train_xy
    spec = MODEL_SPECS["ridge"]
    study = optuna.create_study(direction="minimize")
    study.enqueue_trial({"alpha": 10.0})
    study.optimize(make_objective(spec, X, y), n_trials=1)

    trial = study.trials[0]
    assert trial.value == pytest.approx(np.mean(trial.user_attrs["fold_maes"]))
    assert len(trial.user_attrs["fold_maes"]) == 5
    assert trial.user_attrs["train_end"] == "2022-12-29"


def _pruning_study(pruner, X, y):
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=pruner,
    )
    for lr in [1e-4, 2e-4, 5e-3]:
        study.enqueue_trial({"hidden_layers": "32", "learning_rate": lr,
                             "weight_decay": 1e-4, "batch_size": 64})

    study.optimize(make_objective(DummyTorchSpec(), X, y), n_trials=3)
    return study


def test_dl_objective_reports_and_prunes(train_xy):
    X, y, _ = train_xy
    pruner = make_pruner(DummyTorchSpec())
    pruner._n_startup_trials = 2

    study = _pruning_study(pruner, X, y)

    assert isinstance(pruner, FoldMedianPruner)
    assert [t.state for t in study.trials[:2]] == [TrialState.COMPLETE] * 2
    assert study.trials[2].state == TrialState.PRUNED
    assert study.trials[2].last_step == config.PRUNER_WARMUP_STEPS
    assert len(study.trials[0].intermediate_values) == 5
    assert study.trials[0].user_attrs["best_epochs"] == [7] * 5


def test_stock_median_pruner_misses_running_cv_mae(train_xy):
    """Documents why FoldMedianPruner is used (see study_manager)."""

    X, y, _ = train_xy
    study = _pruning_study(
        optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1), X, y
    )

    assert study.trials[2].state == TrialState.COMPLETE
    assert study.trials[2].value > max(t.value for t in study.trials[:2])


def test_sqlite_persistence_resume_and_trial_cap(tmp_path, train_xy):
    X, y, _ = train_xy
    X, y = X.iloc[:600], y.iloc[:600]
    url = f"sqlite:///{(tmp_path / 'studies.db').as_posix()}"
    spec = MODEL_SPECS["lasso"]

    study = run_study(spec, X, y, n_trials=3, storage_url=url)
    assert count_states(study)["FINISHED"] == 3
    first_params = [t.params for t in study.trials]

    resumed = run_study(spec, X, y, n_trials=3, storage_url=url)
    assert count_states(resumed)["FINISHED"] == 3

    extended = run_study(spec, X, y, n_trials=5, storage_url=url)
    assert count_states(extended)["FINISHED"] == 5
    assert [t.params for t in extended.trials[:3]] == first_params

    _, summary, best = export_studies([spec], tmp_path, storage_url=url)
    assert summary.loc[0, "N_Trials"] == 5
    assert (tmp_path / "all_trials.csv").exists()
    assert json.loads(best.loc[0, "Best_Params"])["alpha"] > 0


def test_sampler_is_reproducible(tmp_path, train_xy):
    X, y, _ = train_xy
    X, y = X.iloc[:500], y.iloc[:500]
    spec = MODEL_SPECS["elastic_net"]

    runs = []
    for name in ("a", "b"):
        url = f"sqlite:///{(tmp_path / f'{name}.db').as_posix()}"
        study = run_study(spec, X, y, n_trials=3, storage_url=url)
        runs.append([(t.params, t.value) for t in study.trials])

    assert runs[0] == runs[1]


@pytest.mark.skipif(not config.STORAGE_PATH.exists(), reason="Optuna studies not run yet")
@pytest.mark.parametrize("key", OPTIMIZABLE_KEYS)
def test_real_studies_have_30_trials_within_search_space(key):
    spec = MODEL_SPECS[key]
    study = load_or_create_study(spec)
    counts = count_states(study)

    assert counts["FINISHED"] == config.N_TRIALS
    assert counts["RUNNING"] == 0
    assert counts["COMPLETE"] >= 1

    for trial in study.trials:
        assert trial.user_attrs.get("train_end", "2022-12-29") <= "2022-12-29"
        for name, value in trial.params.items():
            space = config.SEARCH_SPACES[key][name]
            if space[0] == "categorical":
                assert value in space[1]
            else:
                assert space[1] <= value <= space[2]

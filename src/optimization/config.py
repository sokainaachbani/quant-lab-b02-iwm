"""
D05 - Optuna configuration and search spaces
B02 - IWM

Protocol:
- Objective: mean MAE over 5 TimeSeriesSplit folds of Train (2018-2022).
- Validation and Test are never used inside an objective.
- TPESampler(seed=42, n_startup_trials=10), 30 trials per study.
- MedianPruner for deep learning models only.
- SQLite storage, studies can be resumed.

Documented deviations from the initial specification:
- Ridge alpha upper bound extended from 1000 to 100000: the historical
  grid search selected alpha=1000, i.e. the upper bound of its grid.
- max_features (trees) is searched as a continuous fraction of the 30
  features (0.2 to 1.0) instead of categorical values.
- The MLP hidden_layers are encoded as strings ("64-32") so that Optuna
  can store them as categorical values.
- LSTM / GRU: weight_decay is not searched (fixed at 0, regularization
  is controlled by dropout and early stopping).
- Pruning uses FoldMedianPruner (a MedianPruner comparing the current
  running CV MAE, see study_manager.py): the stock rule compares the
  best value over steps and would almost never prune on this objective.
"""

from src.ml_common import RANDOM_STATE, ROOT


N_TRIALS = 30
SEED = RANDOM_STATE
N_STARTUP_TRIALS = 10
N_SPLITS = 5
DIRECTION = "minimize"
OBJECTIVE_METRIC = "MAE"

PRUNER_STARTUP_TRIALS = 5
PRUNER_WARMUP_STEPS = 1

OPTIMIZATION_DIR = ROOT / "results" / "optimization"
FIGURES_DIR = OPTIMIZATION_DIR / "figures"
STORAGE_PATH = OPTIMIZATION_DIR / "optuna_studies.db"
STORAGE_URL = f"sqlite:///{STORAGE_PATH.as_posix()}"

STUDY_PREFIX = "d05_"


# Each parameter: ("float", low, high, log) | ("int", low, high, step, log)
#                 | ("categorical", [choices])
SEARCH_SPACES = {
    "ridge": {
        "alpha": ("float", 1e-3, 1e5, True),
    },
    "lasso": {
        "alpha": ("float", 1e-5, 10.0, True),
    },
    "elastic_net": {
        "alpha": ("float", 1e-5, 10.0, True),
        "l1_ratio": ("float", 0.05, 0.95, False),
    },
    "decision_tree": {
        "max_depth": ("int", 2, 12, 1, False),
        "min_samples_split": ("int", 2, 100, 1, False),
        "min_samples_leaf": ("int", 1, 100, 1, True),
        "max_features": ("float", 0.2, 1.0, False),
    },
    "random_forest": {
        "n_estimators": ("int", 100, 500, 50, False),
        "max_depth": ("int", 2, 12, 1, False),
        "min_samples_split": ("int", 2, 100, 1, False),
        "min_samples_leaf": ("int", 1, 100, 1, True),
        "max_features": ("float", 0.2, 1.0, False),
    },
    "gradient_boosting": {
        "n_estimators": ("int", 50, 500, 50, False),
        "learning_rate": ("float", 1e-3, 0.2, True),
        "max_depth": ("int", 1, 5, 1, False),
        "min_samples_leaf": ("int", 5, 100, 1, True),
        "subsample": ("float", 0.5, 1.0, False),
    },
    "xgboost": {
        "n_estimators": ("int", 50, 500, 50, False),
        "learning_rate": ("float", 1e-3, 0.3, True),
        "max_depth": ("int", 1, 6, 1, False),
        "min_child_weight": ("float", 1.0, 100.0, True),
        "subsample": ("float", 0.5, 1.0, False),
        "colsample_bytree": ("float", 0.3, 1.0, False),
        "reg_lambda": ("float", 1e-3, 100.0, True),
    },
    "mlp": {
        "hidden_layers": ("categorical", ["16", "32", "64", "32-16", "64-32"]),
        "learning_rate": ("float", 1e-4, 1e-2, True),
        "weight_decay": ("float", 1e-6, 1e-1, True),
        "batch_size": ("categorical", [32, 64, 128]),
    },
    "lstm": {
        "sequence_length": ("categorical", [10, 20, 30]),
        "hidden_size": ("categorical", [16, 32, 64]),
        "num_layers": ("int", 1, 2, 1, False),
        "dropout": ("float", 0.0, 0.5, False),
        "learning_rate": ("float", 1e-4, 1e-2, True),
        "batch_size": ("categorical", [32, 64, 128]),
    },
    "gru": {
        "sequence_length": ("categorical", [10, 20, 30]),
        "hidden_size": ("categorical", [16, 32, 64]),
        "num_layers": ("int", 1, 2, 1, False),
        "dropout": ("float", 0.0, 0.5, False),
        "learning_rate": ("float", 1e-4, 1e-2, True),
        "batch_size": ("categorical", [32, 64, 128]),
    },
}


def suggest_params(trial, model_key):
    """Sample one configuration of `model_key` from its search space."""

    params = {}

    for name, spec in SEARCH_SPACES[model_key].items():
        kind = spec[0]

        if kind == "float":
            _, low, high, log = spec
            params[name] = trial.suggest_float(name, low, high, log=log)
        elif kind == "int":
            _, low, high, step, log = spec
            params[name] = trial.suggest_int(
                name, low, high, step=step, log=log
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec[1])
        else:
            raise ValueError(f"Type de paramètre inconnu : {kind}")

    return params


def study_name(model_key):
    return f"{STUDY_PREFIX}{model_key}"

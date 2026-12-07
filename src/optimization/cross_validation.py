"""
D05 - Chronological cross-validation on Train
B02 - IWM

TimeSeriesSplit(n_splits=5): each fold trains on an expanding window
of past observations and is evaluated on the following block.

Every fold builds a fresh model: scalers (Pipeline for linear models,
internal scaler for PyTorch models) are fitted on the training part of
the fold only and applied unchanged to its evaluation part.
"""

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import TimeSeriesSplit

from src.ml_common import RANDOM_STATE, calculate_metrics
from src.optimization.config import N_SPLITS


def time_series_folds(n_samples, n_splits=N_SPLITS):
    return list(TimeSeriesSplit(n_splits=n_splits).split(np.arange(n_samples)))


def cross_validate(
    spec,
    params,
    X,
    y,
    n_splits=N_SPLITS,
    seed=RANDOM_STATE,
    on_fold_end=None,
):
    """
    Evaluate `params` of the model `spec` on the chronological folds of
    (X, y). X must be indexed by increasing decision dates.

    on_fold_end(fold_index, running_mean_mae, fold_result) is called
    after each fold (used for Optuna reporting / pruning).
    """

    if not X.index.is_monotonic_increasing:
        raise ValueError("X doit être trié chronologiquement.")

    folds = []

    for k, (train_idx, eval_idx) in enumerate(
        time_series_folds(len(X), n_splits)
    ):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_eval, y_eval = X.iloc[eval_idx], y.iloc[eval_idx]

        if X_train.index.max() >= X_eval.index.min():
            raise RuntimeError("Fold non chronologique.")

        model = spec.build(params, seed=seed)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_eval)
        predict_time = time.perf_counter() - start

        metrics = calculate_metrics(y_eval.to_numpy(), predictions)

        result = {
            "fold": k + 1,
            "train_start": X_train.index.min(),
            "train_end": X_train.index.max(),
            "eval_start": X_eval.index.min(),
            "eval_end": X_eval.index.max(),
            "n_train": len(X_train),
            "n_eval": len(X_eval),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "Directional_Accuracy": metrics["Directional_Accuracy"],
            "fit_time": fit_time,
            "predict_time": predict_time,
            "convergence_warnings": sum(
                issubclass(w.category, ConvergenceWarning) for w in caught
            ),
        }

        if spec.is_torch:
            result["best_epoch"] = model.best_epoch_
            result["n_params"] = model.n_params_

        folds.append(result)

        if on_fold_end is not None:
            running_mean = float(np.mean([f["MAE"] for f in folds]))
            on_fold_end(k, running_mean, result)

    fold_maes = [f["MAE"] for f in folds]

    summary = {
        "mean_mae": float(np.mean(fold_maes)),
        "std_mae": float(np.std(fold_maes)),
        "fold_maes": fold_maes,
        "fold_rmses": [f["RMSE"] for f in folds],
        "fit_time_total": float(sum(f["fit_time"] for f in folds)),
        "convergence_warnings": int(
            sum(f["convergence_warnings"] for f in folds)
        ),
        "folds": folds,
    }

    if spec.is_torch:
        summary["best_epochs"] = [int(f["best_epoch"]) for f in folds]
        summary["n_params"] = int(folds[-1]["n_params"])

    return summary


def final_epochs(best_epochs):
    """Number of epochs for the final refit on Train (median over folds)."""

    return max(int(round(float(np.median(best_epochs)))), 1)

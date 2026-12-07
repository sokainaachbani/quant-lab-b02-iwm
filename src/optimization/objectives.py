"""
D05 - Optuna objective functions
B02 - IWM

One factory for the three families (linear, tree-based, deep learning),
so that the evaluation protocol is strictly identical:

    objective = mean(MAE_fold_1, ..., MAE_fold_5)   on Train only

Deep learning models report the running mean MAE after each fold; the
MedianPruner can then stop unpromising trials (step = fold index).
"""

import optuna

from src.optimization.config import N_SPLITS, SEED, suggest_params
from src.optimization.cross_validation import cross_validate


def make_objective(spec, X_train, y_train, n_splits=N_SPLITS, seed=SEED):
    """
    X_train / y_train must be the Train split (or a subset of it).
    The objective never receives Validation or Test data.
    """

    def objective(trial):
        params = suggest_params(trial, spec.key)

        trial.set_user_attr("seed", seed)
        trial.set_user_attr("n_splits", n_splits)
        trial.set_user_attr("train_start", str(X_train.index.min().date()))
        trial.set_user_attr("train_end", str(X_train.index.max().date()))

        fold_maes = []

        def on_fold_end(k, running_mean, fold_result):
            fold_maes.append(fold_result["MAE"])
            trial.set_user_attr("fold_maes", list(fold_maes))

            if spec.is_torch:
                trial.report(running_mean, step=k)
                if trial.should_prune():
                    raise optuna.TrialPruned(
                        f"Pruned after fold {k + 1}: running MAE={running_mean:.6f}"
                    )

        result = cross_validate(
            spec, params, X_train, y_train,
            n_splits=n_splits, seed=seed, on_fold_end=on_fold_end,
        )

        trial.set_user_attr("std_mae", result["std_mae"])
        trial.set_user_attr("fold_rmses", result["fold_rmses"])
        trial.set_user_attr("fit_time_total", result["fit_time_total"])
        trial.set_user_attr(
            "convergence_warnings", result["convergence_warnings"]
        )

        if spec.is_torch:
            trial.set_user_attr("best_epochs", result["best_epochs"])
            trial.set_user_attr("n_params", result["n_params"])

        return result["mean_mae"]

    return objective

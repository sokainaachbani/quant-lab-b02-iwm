"""
D05 - Optuna study management (SQLite persistence, resume, export)
B02 - IWM

- One study per model, named "d05_<model_key>", in a single SQLite file.
- Re-running resumes the study and only runs the missing trials, so a
  study never exceeds N_TRIALS finished trials (COMPLETE + PRUNED + FAIL).
- A heartbeat marks trials interrupted by a crash as FAIL on resume.
- On resume the TPE sampler is re-seeded: the remaining trials are
  reproducible run-to-run but not identical to an uninterrupted run.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from src.optimization.config import (
    DIRECTION,
    N_STARTUP_TRIALS,
    N_TRIALS,
    PRUNER_STARTUP_TRIALS,
    PRUNER_WARMUP_STEPS,
    SEED,
    STORAGE_URL,
    study_name,
)
from src.optimization.objectives import make_objective


FINISHED_STATES = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)


def make_storage(storage_url=STORAGE_URL):
    if storage_url.startswith("sqlite:///"):
        Path(storage_url.replace("sqlite:///", "")).parent.mkdir(
            parents=True, exist_ok=True
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.storages.RDBStorage(
            url=storage_url,
            heartbeat_interval=60,
            grace_period=180,
        )


def make_sampler(seed=SEED):
    return optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=N_STARTUP_TRIALS,
    )


class FoldMedianPruner(optuna.pruners.MedianPruner):
    """
    Median pruning on the running cross-validation MAE.

    optuna's MedianPruner compares the best intermediate value of a trial
    over all its steps. Here the value at step k is the mean MAE of folds
    1..k, which mostly reflects the volatility of the folds, not training
    progress: its minimum is almost always fold 1 (calm 2018-2019), so the
    stock rule would hardly ever prune. This pruner compares the value at
    the current step with the median of the COMPLETE trials at that step.
    """

    def prune(self, study, trial):
        step = trial.last_step
        if step is None or step < self._n_warmup_steps:
            return False

        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if len(completed) < self._n_startup_trials:
            return False

        others = [
            t.intermediate_values[step]
            for t in completed if step in t.intermediate_values
        ]
        if len(others) < self._n_min_trials:
            return False

        return trial.intermediate_values[step] > float(np.median(others))


def make_pruner(spec):
    if spec.is_torch:
        return FoldMedianPruner(
            n_startup_trials=PRUNER_STARTUP_TRIALS,
            n_warmup_steps=PRUNER_WARMUP_STEPS,
        )
    return optuna.pruners.NopPruner()


def load_or_create_study(spec, storage_url=STORAGE_URL, seed=SEED):
    return optuna.create_study(
        study_name=study_name(spec.key),
        storage=make_storage(storage_url),
        sampler=make_sampler(seed),
        pruner=make_pruner(spec),
        direction=DIRECTION,
        load_if_exists=True,
    )


def count_states(study):
    counts = {state.name: 0 for state in FINISHED_STATES}
    counts["RUNNING"] = 0

    for trial in study.get_trials(deepcopy=False):
        if trial.state.name in counts:
            counts[trial.state.name] += 1

    counts["FINISHED"] = sum(counts[s.name] for s in FINISHED_STATES)

    return counts


def _log_trial(study, trial):
    value = "-" if trial.value is None else f"{trial.value:.6f}"
    if trial.state == TrialState.PRUNED:
        value = f"{value} (partiel, {trial.last_step + 1} folds)"
    duration = (
        trial.duration.total_seconds() if trial.duration is not None else 0.0
    )

    best = "-"
    try:
        best = f"{study.best_value:.6f}"
    except ValueError:
        pass

    print(
        f"  [{study.study_name}] trial {trial.number:02d} "
        f"{trial.state.name:8s} MAE={value} best={best} "
        f"({duration:.1f}s) {trial.params}",
        flush=True,
    )


def run_study(
    spec,
    X_train,
    y_train,
    n_trials=N_TRIALS,
    storage_url=STORAGE_URL,
    seed=SEED,
    n_splits=None,
):
    """Run (or resume) the study of `spec` until it has n_trials trials."""

    study = load_or_create_study(spec, storage_url=storage_url, seed=seed)

    done = count_states(study)["FINISHED"]
    remaining = max(n_trials - done, 0)

    print(
        f"\n[{spec.name}] {done} essais existants -> "
        f"{remaining} essais à exécuter",
        flush=True,
    )

    if remaining > 0:
        kwargs = {} if n_splits is None else {"n_splits": n_splits}
        objective = make_objective(spec, X_train, y_train, seed=seed, **kwargs)

        study.optimize(
            objective,
            n_trials=remaining,
            catch=(Exception,),
            callbacks=[_log_trial],
            gc_after_trial=True,
        )

    return study


# ============================================================
# EXPORT
# ============================================================

def trials_dataframe(study, model_key):
    rows = []

    for trial in study.get_trials(deepcopy=False):
        duration = (
            trial.duration.total_seconds()
            if trial.duration is not None else None
        )

        last_step = (
            max(trial.intermediate_values) if trial.intermediate_values else None
        )

        # Optuna stores the last intermediate value of a PRUNED trial as
        # its value: a partial running mean, not the 5-fold objective.
        row = {
            "Model": model_key,
            "Study": study.study_name,
            "Trial": trial.number,
            "State": trial.state.name,
            "Objective_CV_MAE": (
                trial.value if trial.state == TrialState.COMPLETE else None
            ),
            "Duration_Seconds": duration,
            "Datetime_Start": trial.datetime_start,
            "Datetime_Complete": trial.datetime_complete,
            "Params": json.dumps(trial.params),
            "Last_Reported_Step": last_step,
            "Folds_Evaluated": None if last_step is None else last_step + 1,
            "Last_Running_CV_MAE": (
                trial.intermediate_values[last_step]
                if last_step is not None else None
            ),
        }

        for name, value in trial.params.items():
            row[f"param_{name}"] = value

        for name, value in trial.user_attrs.items():
            row[f"attr_{name}"] = (
                json.dumps(value) if isinstance(value, (list, dict)) else value
            )

        rows.append(row)

    return pd.DataFrame(rows)


def study_summary(study, spec):
    counts = count_states(study)
    complete = [
        t for t in study.get_trials(deepcopy=False)
        if t.state == TrialState.COMPLETE
    ]
    durations = [
        t.duration.total_seconds()
        for t in study.get_trials(deepcopy=False)
        if t.duration is not None
    ]

    summary = {
        "Model": spec.key,
        "Model_Name": spec.name,
        "Family": spec.family,
        "Study": study.study_name,
        "N_Trials": counts["FINISHED"],
        "COMPLETE": counts["COMPLETE"],
        "PRUNED": counts["PRUNED"],
        "FAIL": counts["FAIL"],
        "RUNNING": counts["RUNNING"],
        "Total_Duration_Seconds": float(sum(durations)),
        "Mean_Trial_Duration_Seconds": (
            float(sum(durations) / len(durations)) if durations else None
        ),
        "Best_Trial": None,
        "Best_CV_MAE": None,
        "Best_Params": None,
        "Sampler": "TPESampler(seed=42, n_startup_trials=10)",
        "Pruner": type(study.pruner).__name__,
    }

    if complete:
        best = study.best_trial
        summary.update({
            "Best_Trial": best.number,
            "Best_CV_MAE": best.value,
            "Best_Params": json.dumps(best.params),
            "Best_Fold_MAEs": json.dumps(best.user_attrs.get("fold_maes")),
            "Best_Epochs": json.dumps(best.user_attrs.get("best_epochs")),
        })

    return summary


def export_studies(specs, output_dir, storage_url=STORAGE_URL):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_trials = []
    summaries = []

    for spec in specs:
        study = load_or_create_study(spec, storage_url=storage_url)
        all_trials.append(trials_dataframe(study, spec.key))
        summaries.append(study_summary(study, spec))

    all_trials_df = pd.concat(all_trials, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    best_params_df = summary_df.reindex(columns=[
        "Model", "Model_Name", "Family", "Best_Trial", "Best_CV_MAE",
        "Best_Params", "Best_Epochs", "COMPLETE", "PRUNED", "FAIL",
    ])

    all_trials_df.to_csv(output_dir / "all_trials.csv", index=False)
    summary_df.to_csv(output_dir / "optimization_summary.csv", index=False)
    best_params_df.to_csv(output_dir / "best_params.csv", index=False)

    return all_trials_df, summary_df, best_params_df

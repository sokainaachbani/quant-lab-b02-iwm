"""
D05 - Optuna figures (real trials only, read from the SQLite storage)
B02 - IWM

- optimization_history.png     : objective per trial + best-so-far
- param_importances.png        : fANOVA importance of each hyperparameter
- parallel_coordinates_<m>.png : hyperparameters vs objective
- dl_intermediate_values.png   : running CV MAE per fold (pruning)
"""

from pathlib import Path
import math
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.trial import TrialState

from src.optimization.config import STORAGE_URL
from src.optimization.study_manager import load_or_create_study


MAE_LABEL = "MAE CV moyenne (rendement décimal)"


def _grid(n, ncols=5, size=(4.2, 3.4)):
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows),
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_optimization_histories(studies, path):
    fig, axes = _grid(len(studies))

    for ax, (spec, study) in zip(axes, studies):
        trials = study.get_trials(deepcopy=False)
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        pruned = [
            t for t in trials
            if t.state == TrialState.PRUNED and t.intermediate_values
        ]

        if complete:
            numbers = [t.number for t in complete]
            values = [t.value for t in complete]
            ax.scatter(numbers, values, s=16, color="tab:blue",
                       label="COMPLETE")

            best_so_far = np.minimum.accumulate(values)
            ax.step(numbers, best_so_far, where="post", color="tab:red",
                    label="Meilleur cumulé")

        if pruned:
            ax.scatter(
                [t.number for t in pruned],
                [t.intermediate_values[max(t.intermediate_values)]
                 for t in pruned],
                marker="x", s=22, color="tab:gray",
                label="PRUNED (MAE partielle, non comparable)",
            )

        ax.set_title(spec.name)
        ax.set_xlabel("Numéro d'essai")
        ax.set_ylabel(MAE_LABEL, fontsize=8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Historique des optimisations Optuna "
        "(objectif : MAE moyenne TimeSeriesSplit 5 folds sur Train)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def compute_importances(study):
    complete = [
        t for t in study.get_trials(deepcopy=False)
        if t.state == TrialState.COMPLETE
    ]
    if len(complete) < 2:
        return {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.importance.get_param_importances(study)


def plot_param_importances(studies, path):
    fig, axes = _grid(len(studies))
    rows = []

    for ax, (spec, study) in zip(axes, studies):
        importances = compute_importances(study)

        for name, value in importances.items():
            rows.append((spec.key, name, value))

        if importances:
            names = list(importances)[::-1]
            values = [importances[n] for n in names]
            ax.barh(names, values, color="tab:green")

        ax.set_title(spec.name)
        ax.set_xlabel("Importance relative (fANOVA, somme = 1)")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3, axis="x")

    fig.suptitle(
        "Importance des hyperparamètres (essais COMPLETE)", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

    return rows


def plot_parallel_coordinates(spec, study, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ax = optuna.visualization.matplotlib.plot_parallel_coordinate(study)

    fig = ax.figure
    fig.set_size_inches(11, 5)
    ax.set_title(
        f"Parallel Coordinates - {spec.name} "
        f"(couleur = {MAE_LABEL})"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_dl_intermediate_values(studies, path):
    dl = [(spec, study) for spec, study in studies if spec.is_torch]
    if not dl:
        return

    fig, axes = plt.subplots(1, len(dl), figsize=(5 * len(dl), 4),
                             squeeze=False)

    for ax, (spec, study) in zip(axes.flat, dl):
        for trial in study.get_trials(deepcopy=False):
            if not trial.intermediate_values:
                continue
            steps = sorted(trial.intermediate_values)
            values = [trial.intermediate_values[s] for s in steps]
            style = (
                dict(color="tab:gray", alpha=0.6, linestyle="--")
                if trial.state == TrialState.PRUNED
                else dict(color="tab:blue", alpha=0.5)
            )
            ax.plot([s + 1 for s in steps], values, marker="o",
                    markersize=3, **style)

        ax.plot([], [], color="tab:blue", label="COMPLETE")
        ax.plot([], [], color="tab:gray", linestyle="--", label="PRUNED")
        ax.set_title(spec.name)
        ax.set_xlabel("Fold TimeSeriesSplit")
        ax.set_ylabel("MAE moyenne cumulée (rendement décimal)")
        ax.set_xticks(range(1, 6))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Valeurs intermédiaires et pruning (MedianPruner)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all_studies(specs, output_dir, storage_url=STORAGE_URL):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    studies = [
        (spec, load_or_create_study(spec, storage_url=storage_url))
        for spec in specs
    ]

    plot_optimization_histories(studies, output_dir / "optimization_history.png")
    rows = plot_param_importances(studies, output_dir / "param_importances.png")
    plot_dl_intermediate_values(
        studies, output_dir / "dl_intermediate_values.png"
    )

    for spec, study in studies:
        if len(study.best_trial.params) >= 1:
            plot_parallel_coordinates(
                spec, study, output_dir / f"parallel_coordinates_{spec.key}.png"
            )

    import pandas as pd

    importances = pd.DataFrame(rows, columns=["Model", "Parameter", "Importance"])
    importances.to_csv(output_dir.parent / "param_importances.csv", index=False)

    print(f"[SAVED] Figures Optuna -> {output_dir}")

    return importances

"""
D05 - Benchmark of the 11 models: initial vs Optuna-optimized
B02 - IWM

Protocol:
1. Initial references
   - "Historical": the three D05 models already delivered (Ridge,
     Random Forest, MLP), read from their saved validation predictions.
     Their hyperparameters were selected on Validation: optimistic.
   - "Default": the 11 models with library-default (or a priori)
     hyperparameters, trained on Train only.
2. Optimized: best Optuna trial of each study (CV on Train only),
   refitted on the whole Train split.
   Deep learning models are refitted for the median best epoch of the
   5 folds (no Validation-based early stopping).
3. Evaluation on Validation (2023-2024), same 501 target dates for
   every model.
4. Freeze: models, hyperparameters, seeds and library versions saved.

Test (2025-2026) is never loaded.

Usage (from the repository root):
    python -m src.benchmark_d05
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

from src.ml_common import (
    RANDOM_STATE,
    ROOT,
    calculate_metrics,
    diebold_mariano,
    library_versions,
    load_xy,
    predictions_frame,
    save_json,
)
from src.models.registry import HISTORICAL_RESULTS, MODEL_SPECS
from src.optimization import config
from src.optimization.cross_validation import cross_validate, final_epochs
from src.optimization.study_manager import count_states, load_or_create_study


RESULTS_ML = ROOT / "results" / "ml"
BASELINE_DIR = RESULTS_ML / "baseline"
OPTIMIZED_DIR = RESULTS_ML / "optimized"
COMPARISON_DIR = RESULTS_ML / "comparison"
FIGURES_DIR = COMPARISON_DIR / "figures"

MODELS_DIR = ROOT / "models"
MODELS_INITIAL = MODELS_DIR / "initial"
MODELS_OPTIMIZED = MODELS_DIR / "optimized"

NAIVE_BASELINES_FILE = (
    RESULTS_ML / "baselines" / "baselines_validation_predictions.csv"
)
NAIVE_BASELINES = {
    "Historical_Mean": "Historical Mean (baseline)",
    "Zero_Return": "Zero Return (baseline)",
}

FAMILY_COLORS = {
    "Linear": "tab:blue",
    "Machine Learning": "tab:green",
    "Deep Learning": "tab:purple",
    "Baseline": "tab:gray",
}

REGIME_FEATURE = "IWM_Vol_20"


# ============================================================
# 1. UTILITIES
# ============================================================

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def model_complexity(spec, model):
    """Return (value, unit) describing the size of a fitted model."""

    if spec.is_torch:
        return model.n_params_, "trainable parameters"

    estimator = model[-1] if hasattr(model, "steps") else model
    name = type(estimator).__name__

    if hasattr(estimator, "coef_"):
        return int(np.sum(estimator.coef_ != 0)) + 1, "non-zero coefficients + intercept"

    if name == "DecisionTreeRegressor":
        return int(estimator.get_n_leaves()), "leaves"

    if name == "RandomForestRegressor":
        return int(sum(t.get_n_leaves() for t in estimator.estimators_)), "total leaves"

    if name == "GradientBoostingRegressor":
        return int(sum(t[0].get_n_leaves() for t in estimator.estimators_)), "total leaves"

    if name == "XGBRegressor":
        dump = estimator.get_booster().get_dump()
        return int(sum(tree.count("leaf=") for tree in dump)), "total leaves"

    return None, None


def save_model(spec, model, path_without_suffix):
    path_without_suffix = Path(path_without_suffix)
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)

    if spec.is_torch:
        path = path_without_suffix.with_suffix(".pt")
        model.save(path)
    else:
        path = path_without_suffix.with_suffix(".joblib")
        joblib.dump(model, path)

    return path


def load_model(spec, path):
    if spec.is_torch:
        from src.models.torch_models import _TorchRegressorBase
        return _TorchRegressorBase.load(path)
    return joblib.load(path)


# ============================================================
# 2. INITIAL (HISTORICAL) ARTIFACTS
# ============================================================

def preserve_historical_models():
    """
    Copy (never move or overwrite) the historical D05 models into
    models/initial/. The originals stay in models/.
    """

    MODELS_INITIAL.mkdir(parents=True, exist_ok=True)
    manifest = {}

    for key, files in HISTORICAL_RESULTS.items():
        source = ROOT / files["model"]
        target = MODELS_INITIAL / source.name

        if not target.exists():
            shutil.copy2(source, target)
        elif sha256(target) != sha256(source):
            raise RuntimeError(
                f"{relative(target)} diffère de l'original : copie non écrasée."
            )

        manifest[key] = {
            "original": files["model"],
            "copy": relative(target),
            "sha256": sha256(source),
            "selection_protocol": "Grid search on Validation MAE (historical D05)",
            "hyperparameters": MODEL_SPECS[key].historical_params,
        }

    save_json(manifest, MODELS_INITIAL / "initial_models_manifest.json")

    return manifest


def historical_results(meta_val, y_val):
    rows = []
    predictions = {}

    for key, files in HISTORICAL_RESULTS.items():
        spec = MODEL_SPECS[key]
        df = pd.read_csv(ROOT / files["predictions"], parse_dates=["Date", "Target_Date"])

        if not (
            df["Target_Date"].reset_index(drop=True)
            .equals(meta_val["Target_Date"].reset_index(drop=True))
        ):
            raise ValueError(f"Dates historiques non alignées : {key}")

        if not np.allclose(df["Actual_Return"], y_val.to_numpy(), atol=1e-10):
            raise ValueError(f"Rendements réels différents : {key}")

        comparison = pd.read_csv(ROOT / files["comparison"])
        best = comparison.loc[comparison["MAE"].idxmin()]

        metrics = calculate_metrics(y_val.to_numpy(), df["Predicted_Return"].to_numpy())
        predictions[key] = df["Predicted_Return"].to_numpy()

        rows.append({
            "Model_Key": key,
            "Model": spec.name,
            "Family": spec.family,
            "Reference": "Historical (selected on Validation)",
            "Hyperparameters": json.dumps(spec.historical_params),
            **metrics,
            "Training_Time_Seconds": float(best["Training_Time_Seconds"]),
            "Prediction_Time_Seconds": np.nan,
            "N_Params": int(best["Params"]) if "Params" in best else np.nan,
            "Seed": RANDOM_STATE,
            "Source": files["predictions"],
        })

    return pd.DataFrame(rows), predictions


# ============================================================
# 3. FIT / EVALUATE
# ============================================================

def fit_and_evaluate(spec, params, X_train, y_train, X_val, y_val, n_epochs=None, seed=RANDOM_STATE):
    model = spec.build(params, seed=seed)

    start = time.perf_counter()
    if spec.is_torch:
        model.fit(X_train, y_train, n_epochs=n_epochs)
    else:
        model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    complexity, complexity_unit = model_complexity(spec, model)

    result = {
        **calculate_metrics(y_val.to_numpy(), predictions),
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time,
        "Complexity": complexity,
        "Complexity_Unit": complexity_unit,
        "N_Params": model.n_params_ if spec.is_torch else np.nan,
        "Final_Epochs": n_epochs if spec.is_torch else np.nan,
        "Seed": seed,
    }

    return result, model, np.asarray(predictions, dtype=float)


def run_default(spec, X_train, y_train, X_val, y_val):
    params = spec.default_params

    cv = cross_validate(spec, params, X_train, y_train, n_splits=config.N_SPLITS)
    n_epochs = final_epochs(cv["best_epochs"]) if spec.is_torch else None

    result, model, predictions = fit_and_evaluate(
        spec, params, X_train, y_train, X_val, y_val, n_epochs=n_epochs,
    )

    result.update({
        "Model_Key": spec.key,
        "Model": spec.name,
        "Family": spec.family,
        "Reference": "Default (Train only)",
        "Hyperparameters": json.dumps(params),
        "CV_MAE": cv["mean_mae"],
        "CV_MAE_Std": cv["std_mae"],
        "CV_Fold_MAEs": json.dumps(cv["fold_maes"]),
        "CV_Best_Epochs": json.dumps(cv.get("best_epochs")),
    })

    fold_rows = [
        {"Model_Key": spec.key, **{k: v for k, v in fold.items()}}
        for fold in cv["folds"]
    ]

    return result, model, predictions, fold_rows


def run_optimized(spec, X_train, y_train, X_val, y_val, default_entry):
    if not spec.optimizable:
        result = dict(default_entry["result"])
        result.update({
            "Reference": "Not optimized (no hyperparameter)",
            "Optuna_Status": "NOT OPTIMIZED",
            "Best_Trial": np.nan,
            "N_Trials": 0,
            "COMPLETE": 0,
            "PRUNED": 0,
            "FAIL": 0,
        })
        return result, default_entry["model"], default_entry["predictions"]

    study = load_or_create_study(spec)
    counts = count_states(study)

    if counts["FINISHED"] != config.N_TRIALS:
        print(
            f"[WARNING] {spec.name}: {counts['FINISHED']} essais terminés "
            f"(attendu : {config.N_TRIALS})"
        )

    best = study.best_trial
    params = dict(best.params)
    n_epochs = (
        final_epochs(best.user_attrs["best_epochs"]) if spec.is_torch else None
    )

    result, model, predictions = fit_and_evaluate(
        spec, params, X_train, y_train, X_val, y_val, n_epochs=n_epochs,
    )

    result.update({
        "Model_Key": spec.key,
        "Model": spec.name,
        "Family": spec.family,
        "Reference": "Optimized (Optuna, CV on Train)",
        "Hyperparameters": json.dumps(params),
        "CV_MAE": best.value,
        "CV_MAE_Std": best.user_attrs.get("std_mae"),
        "CV_Fold_MAEs": json.dumps(best.user_attrs.get("fold_maes")),
        "CV_Best_Epochs": json.dumps(best.user_attrs.get("best_epochs")),
        "Optuna_Status": best.state.name,
        "Best_Trial": best.number,
        "N_Trials": counts["FINISHED"],
        "COMPLETE": counts["COMPLETE"],
        "PRUNED": counts["PRUNED"],
        "FAIL": counts["FAIL"],
    })

    return result, model, predictions


# ============================================================
# 4. COMPARISON TABLES
# ============================================================

def gain(initial, optimized):
    if initial is None or not np.isfinite(initial):
        return np.nan
    return (initial - optimized) / initial * 100


def build_comparison(default_df, optimized_df, historical_df):
    hist = historical_df.set_index("Model_Key")
    default = default_df.set_index("Model_Key")
    rows = []

    for _, opt in optimized_df.iterrows():
        key = opt["Model_Key"]
        d = default.loc[key]
        h = hist.loc[key] if key in hist.index else None

        mae_hist = h["MAE"] if h is not None else np.nan

        rows.append({
            "Model_Key": key,
            "Model": opt["Model"],
            "Family": opt["Family"],
            "MAE_Historical": mae_hist,
            "MAE_Default": d["MAE"],
            "MAE_Optimized": opt["MAE"],
            "Gain_vs_Default_%": gain(d["MAE"], opt["MAE"]),
            "Gain_vs_Historical_%": gain(mae_hist, opt["MAE"]),
            "CV_MAE_Default": d["CV_MAE"],
            "CV_MAE_Optimized": opt["CV_MAE"],
            "Gain_CV_%": gain(d["CV_MAE"], opt["CV_MAE"]),
            "RMSE_Historical": h["RMSE"] if h is not None else np.nan,
            "RMSE_Default": d["RMSE"],
            "RMSE_Optimized": opt["RMSE"],
            "DA_Historical": h["Directional_Accuracy"] if h is not None else np.nan,
            "DA_Default": d["Directional_Accuracy"],
            "DA_Optimized": opt["Directional_Accuracy"],
            "R2_Default": d["R2"],
            "R2_Optimized": opt["R2"],
            "Training_Time_Default_s": d["Training_Time_Seconds"],
            "Training_Time_Optimized_s": opt["Training_Time_Seconds"],
            "Prediction_Time_Optimized_s": opt["Prediction_Time_Seconds"],
            "Complexity_Default": d["Complexity"],
            "Complexity_Optimized": opt["Complexity"],
            "Complexity_Unit": opt["Complexity_Unit"],
            "Position_Changes_Optimized": opt["Position_Changes"],
            "Pct_Positive_Optimized": opt["Pct_Positive_Predictions"],
        })

    return pd.DataFrame(rows)


def naive_baselines(meta_val, y_val):
    df = pd.read_csv(NAIVE_BASELINES_FILE, parse_dates=["Date", "Target_Date"])

    if not df["Target_Date"].reset_index(drop=True).equals(
        meta_val["Target_Date"].reset_index(drop=True)
    ):
        raise ValueError("Dates des baselines non alignées.")

    rows, predictions = [], {}

    for column, name in NAIVE_BASELINES.items():
        values = df[column].to_numpy(dtype=float)
        predictions[name] = values
        rows.append({
            "Model_Key": column.lower(),
            "Model": name,
            "Family": "Baseline",
            **calculate_metrics(y_val.to_numpy(), values),
        })

    return pd.DataFrame(rows), predictions


def regime_analysis(X_train, X_val, y_val, prediction_sets):
    """
    MAE / DA by volatility regime on Validation. The threshold is the
    Train median of IWM_Vol_20 (20-day volatility known at close t).
    """

    threshold = float(X_train[REGIME_FEATURE].median())
    high = (X_val[REGIME_FEATURE] > threshold).to_numpy()
    rows = []

    for name, (family, predictions) in prediction_sets.items():
        for regime, mask in [("High volatility", high), ("Low volatility", ~high)]:
            metrics = calculate_metrics(y_val.to_numpy()[mask], predictions[mask])
            rows.append({
                "Model": name,
                "Family": family,
                "Regime": regime,
                "Observations": int(mask.sum()),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "Directional_Accuracy": metrics["Directional_Accuracy"],
            })

    return pd.DataFrame(rows), threshold


# ============================================================
# 5. FIGURES (real results only)
# ============================================================

def _bar_ranking(df, column, path, title, xlabel, reference=None, percent=False):
    data = df.sort_values(column, ascending=not percent).reset_index(drop=True)
    colors = [FAMILY_COLORS[f] for f in data["Family"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(data["Model"], data[column], color=colors)
    ax.invert_yaxis()

    values = data[column].dropna()
    span = values.max() - values.min()
    low = values.min() - 0.6 * span if span > 0 else values.min() * 0.98
    high = values.max() + 0.25 * span if span > 0 else values.max() * 1.02

    for ref_value, ref_label, style in reference or []:
        ax.axvline(ref_value, color="black", linestyle=style, linewidth=1, label=ref_label)
        low, high = min(low, ref_value), max(high, ref_value)

    ax.set_xlim(low, high)
    fmt = "{:.2f} %" if percent else "{:.6f}"
    for i, value in enumerate(data[column]):
        if np.isfinite(value):
            ax.text(value, i, " " + fmt.format(value), va="center", fontsize=8)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=f)
        for f, c in FAMILY_COLORS.items() if f in set(data["Family"])
    ]
    ref_handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + ref_handles, fontsize=8,
              loc="upper right" if not percent else "lower right")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(ranking_df, comparison_df, y_val):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    hist_mean_row = ranking_df[ranking_df["Model"] == NAIVE_BASELINES["Historical_Mean"]].iloc[0]

    _bar_ranking(
        ranking_df, "MAE", FIGURES_DIR / "01_mae_ranking.png",
        "Classement des modèles selon la MAE - Validation 2023-2024 "
        "(501 dates, modèles optimisés)\naxe horizontal tronqué",
        "MAE (rendement journalier décimal)",
    )

    _bar_ranking(
        ranking_df, "RMSE", FIGURES_DIR / "02_rmse_comparison.png",
        "Comparaison de la RMSE - Validation 2023-2024 (modèles optimisés)\n"
        "axe horizontal tronqué",
        "RMSE (rendement journalier décimal)",
    )

    share_up = float(np.mean(y_val.to_numpy() > 0) * 100)
    da_df = ranking_df.dropna(subset=["Directional_Accuracy"])
    _bar_ranking(
        da_df, "Directional_Accuracy", FIGURES_DIR / "03_directional_accuracy.png",
        "Directional Accuracy - Validation 2023-2024 (modèles optimisés)",
        "Directional Accuracy (%)",
        reference=[
            (50.0, "50 % (hasard)", ":"),
            (share_up, f"{share_up:.2f} % = toujours Long", "--"),
        ],
        percent=True,
    )

    # MAE initial vs optimized
    data = comparison_df.reset_index(drop=True)
    x = np.arange(len(data))
    width = 0.27

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width, data["MAE_Historical"], width, label="Historique (sélection sur Validation)", color="tab:orange")
    ax.bar(x, data["MAE_Default"], width, label="Défaut (Train seul)", color="tab:gray")
    ax.bar(x + width, data["MAE_Optimized"], width, label="Optimisé Optuna (CV sur Train)", color="tab:blue")
    ax.axhline(hist_mean_row["MAE"], color="black", linestyle="--", linewidth=1,
               label=f"Historical Mean baseline ({hist_mean_row['MAE']:.6f})")

    finite = pd.concat([data["MAE_Historical"], data["MAE_Default"], data["MAE_Optimized"]]).dropna()
    ax.set_ylim(finite.min() * 0.97, min(finite.max(), finite.quantile(0.9) * 1.15) * 1.02)
    y_low, y_high = ax.get_ylim()
    for i, row in data.iterrows():
        if row["MAE_Default"] > y_high:
            ax.text(i, y_high - 0.04 * (y_high - y_low),
                    f"{row['MAE_Default']:.4f}\n(hors échelle)",
                    ha="center", va="top", fontsize=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(data["Model"], rotation=30, ha="right")
    ax.set_ylabel("MAE Validation (rendement journalier décimal)")
    ax.set_title("MAE initiale versus optimisée - Validation 2023-2024 (axe vertical tronqué)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_mae_initial_vs_optimized.png", dpi=130)
    plt.close(fig)

    # Training time
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, data["Training_Time_Default_s"], width, label="Défaut", color="tab:gray")
    ax.bar(x + width / 2, data["Training_Time_Optimized_s"], width, label="Optimisé", color="tab:blue")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(data["Model"], rotation=30, ha="right")
    ax.set_ylabel("Temps d'entraînement sur Train (secondes, échelle log)")
    ax.set_title("Temps d'entraînement final sur Train 2018-2022 (CPU)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_training_time.png", dpi=130)
    plt.close(fig)


# ============================================================
# 6. MAIN
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for directory in [BASELINE_DIR / "predictions", OPTIMIZED_DIR / "predictions",
                      COMPARISON_DIR, FIGURES_DIR, MODELS_INITIAL, MODELS_OPTIMIZED]:
        directory.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("D05 - BENCHMARK 11 MODELES | B02 - IWM")
    print("=" * 70)

    X_train, y_train, meta_train = load_xy("train")
    X_val, y_val, meta_val = load_xy("validation")

    if X_train.index.max() >= X_val.index.min():
        raise RuntimeError("Train et Validation se chevauchent.")

    print(f"[OK] Train      : {len(X_train)} obs ({X_train.index.min().date()} -> {X_train.index.max().date()})")
    print(f"[OK] Validation : {len(X_val)} obs ({X_val.index.min().date()} -> {X_val.index.max().date()})")
    print("[OK] Test       : NON chargé")

    print("\n[1/6] Conservation des modèles historiques...")
    preserve_historical_models()
    historical_df, historical_predictions = historical_results(meta_val, y_val)
    historical_df.to_csv(BASELINE_DIR / "historical_validation_results.csv", index=False)

    specs = [MODEL_SPECS[k] for k in args.models]
    default_rows, optimized_rows, cv_fold_rows = [], [], []
    aligned = meta_val[["Date", "Target_Date"]].copy()
    aligned["Actual_Return"] = y_val.to_numpy()
    frozen = {}

    print("\n[2/6] Modèles par défaut puis optimisés (fit Train -> Validation)...")
    for spec in specs:
        result, model, predictions, folds = run_default(spec, X_train, y_train, X_val, y_val)
        default_rows.append(result)
        cv_fold_rows.extend(folds)
        default_path = save_model(spec, model, MODELS_INITIAL / "defaults" / spec.key)
        predictions_frame(meta_val, y_val, predictions).to_csv(
            BASELINE_DIR / "predictions" / f"{spec.key}_default_validation_predictions.csv",
            index=False,
        )
        aligned[f"{spec.key}__default"] = predictions
        default_entry = {"result": result, "model": model, "predictions": predictions}

        opt_result, opt_model, opt_predictions = run_optimized(
            spec, X_train, y_train, X_val, y_val, default_entry,
        )
        optimized_rows.append(opt_result)
        opt_path = save_model(spec, opt_model, MODELS_OPTIMIZED / spec.key)
        predictions_frame(meta_val, y_val, opt_predictions).to_csv(
            OPTIMIZED_DIR / "predictions" / f"{spec.key}_optimized_validation_predictions.csv",
            index=False,
        )
        aligned[f"{spec.key}__optimized"] = opt_predictions

        reloaded = load_model(spec, opt_path)
        if not np.allclose(reloaded.predict(X_val), opt_predictions, atol=1e-10):
            raise RuntimeError(f"Rechargement incohérent : {spec.key}")

        frozen[spec.key] = {
            "model": spec.name,
            "family": spec.family,
            "file": relative(opt_path),
            "sha256": sha256(opt_path),
            "default_model_file": relative(default_path),
            "hyperparameters": json.loads(opt_result["Hyperparameters"]),
            "default_hyperparameters": spec.default_params,
            "seed": RANDOM_STATE,
            "final_epochs": (
                int(opt_result["Final_Epochs"]) if spec.is_torch else None
            ),
            "optuna_study": config.study_name(spec.key) if spec.optimizable else None,
            "best_trial": (
                None if not spec.optimizable else int(opt_result["Best_Trial"])
            ),
            "cv_mae": opt_result["CV_MAE"],
            "validation_mae": opt_result["MAE"],
        }

        print(
            f"  {spec.name:24s} | default MAE={result['MAE']:.6f} "
            f"| optimized MAE={opt_result['MAE']:.6f} "
            f"| DA={opt_result['Directional_Accuracy']:.2f}% "
            f"| CV={opt_result['CV_MAE']:.6f}",
            flush=True,
        )

    default_df = pd.DataFrame(default_rows)
    optimized_df = pd.DataFrame(optimized_rows)

    print("\n[3/6] Tables de comparaison...")
    default_df.to_csv(BASELINE_DIR / "default_benchmark_validation.csv", index=False)
    pd.DataFrame(cv_fold_rows).to_csv(BASELINE_DIR / "default_cv_folds.csv", index=False)
    optimized_df.to_csv(OPTIMIZED_DIR / "optimized_benchmark_validation.csv", index=False)

    comparison_df = build_comparison(default_df, optimized_df, historical_df)
    comparison_df.to_csv(COMPARISON_DIR / "initial_vs_optimized.csv", index=False)

    naive_df, naive_predictions = naive_baselines(meta_val, y_val)
    for name, values in naive_predictions.items():
        aligned[name] = values
    for key, values in historical_predictions.items():
        aligned[f"{key}__historical"] = values

    ranking_df = pd.concat([
        optimized_df[[
            "Model_Key", "Model", "Family", "MAE", "RMSE", "Directional_Accuracy",
            "R2", "Pct_Positive_Predictions", "Position_Changes",
            "Training_Time_Seconds", "Prediction_Time_Seconds",
            "Complexity", "Complexity_Unit",
        ]],
        naive_df,
    ], ignore_index=True).sort_values("MAE").reset_index(drop=True)
    ranking_df.insert(0, "Rank_MAE", np.arange(1, len(ranking_df) + 1))
    ranking_df["Rank_RMSE"] = ranking_df["RMSE"].rank(method="min").astype(int)
    ranking_df["Rank_DA"] = ranking_df["Directional_Accuracy"].rank(
        ascending=False, method="min"
    )
    ranking_df["Observations"] = len(y_val)
    ranking_df.to_csv(COMPARISON_DIR / "ranking_validation.csv", index=False)

    aligned.to_csv(COMPARISON_DIR / "validation_predictions_aligned.csv", index=False)

    reference = naive_predictions[NAIVE_BASELINES["Historical_Mean"]]
    dm_rows = []
    candidates = [
        (row["Model"], "Optimized", aligned[f"{row['Model_Key']}__optimized"])
        for _, row in optimized_df.iterrows()
    ] + [
        (MODEL_SPECS[key].name, "Historical", aligned[f"{key}__historical"])
        for key in historical_predictions
    ]
    for name, version, predictions in candidates:
        for loss, power in [("Absolute error", 1), ("Squared error", 2)]:
            dm_rows.append({
                "Model": name,
                "Version": version,
                "Reference": NAIVE_BASELINES["Historical_Mean"],
                "Loss": loss,
                "Observations": len(y_val),
                **diebold_mariano(y_val.to_numpy(), predictions, reference, power=power),
            })
    pd.DataFrame(dm_rows).to_csv(
        COMPARISON_DIR / "diebold_mariano_vs_historical_mean.csv", index=False
    )

    print("\n[4/6] Analyse par régime de volatilité (Validation)...")
    prediction_sets = {
        row["Model"]: (row["Family"], aligned[f"{row['Model_Key']}__optimized"].to_numpy())
        for _, row in optimized_df.iterrows()
    }
    prediction_sets[NAIVE_BASELINES["Historical_Mean"]] = (
        "Baseline", naive_predictions[NAIVE_BASELINES["Historical_Mean"]]
    )
    regime_df, threshold = regime_analysis(X_train, X_val, y_val, prediction_sets)
    regime_df["Threshold_IWM_Vol_20_Train_Median"] = threshold
    regime_df.to_csv(COMPARISON_DIR / "regime_analysis_validation.csv", index=False)

    print("\n[5/6] Figures...")
    make_figures(ranking_df, comparison_df, y_val)

    print("\n[6/6] Gel des modèles...")
    save_json(
        {
            "project": "QUANT LAB B02 - IWM - D05",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_period": {
                "start": str(X_train.index.min().date()),
                "end": str(X_train.index.max().date()),
                "observations": len(X_train),
            },
            "selection": "Optuna best trial (mean MAE, TimeSeriesSplit 5 folds, Train only)",
            "validation_period": {
                "start": str(meta_val["Target_Date"].min().date()),
                "end": str(meta_val["Target_Date"].max().date()),
                "observations": len(X_val),
            },
            "test_used": False,
            "seed": RANDOM_STATE,
            "optuna": {
                "storage": relative(config.STORAGE_PATH),
                "n_trials": config.N_TRIALS,
                "sampler": f"TPESampler(seed={config.SEED}, n_startup_trials={config.N_STARTUP_TRIALS})",
                "pruner_dl": (
                    f"MedianPruner(n_startup_trials={config.PRUNER_STARTUP_TRIALS}, "
                    f"n_warmup_steps={config.PRUNER_WARMUP_STEPS})"
                ),
            },
            "library_versions": library_versions(),
            "models": frozen,
        },
        MODELS_OPTIMIZED / "frozen_models_manifest.json",
    )

    print("\n" + "=" * 70)
    print("CLASSEMENT VALIDATION (modèles optimisés + baselines)")
    print("=" * 70)
    print(ranking_df[["Rank_MAE", "Model", "MAE", "RMSE", "Directional_Accuracy", "R2"]]
          .to_string(index=False))
    print("\nTest dataset : NOT USED")
    print("[SUCCES] Benchmark D05 terminé.")


if __name__ == "__main__":
    main()

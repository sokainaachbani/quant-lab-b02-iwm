"""
D05 post-audit: refresh comparison tables after Historical Mean correction.

Updates ONLY artefacts that depend on the Historical Mean baseline.
Does NOT retrain models, does NOT touch models/optimized/, does NOT
modify the 11 model prediction columns, does NOT load Test, does NOT
run Optuna.

Usage (from repository root):
    python -m src.refresh_historical_mean_comparison
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_d05 import (  # noqa: E402
    COMPARISON_DIR,
    FIGURES_DIR,
    NAIVE_BASELINES,
    NAIVE_BASELINES_FILE,
    make_figures,
    regime_analysis,
)
from src.ml_common import (  # noqa: E402
    calculate_metrics,
    diebold_mariano,
    load_xy,
)

HM_NAME = NAIVE_BASELINES["Historical_Mean"]
ZR_NAME = NAIVE_BASELINES["Zero_Return"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    print("=" * 70)
    print("D05 - REFRESH HISTORICAL MEAN COMPARISON (surgical)")
    print("=" * 70)

    baselines = pd.read_csv(
        NAIVE_BASELINES_FILE, parse_dates=["Date", "Target_Date"]
    )
    if "Historical_Mean" not in baselines.columns:
        raise RuntimeError("Historical_Mean manquant dans les baselines.")

    meta_path = (
        ROOT / "results/ml/baselines/historical_mean_definition.json"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(
        f"[OK] HM canonical = mean(Target) = {meta['historical_mean_value']:.12f}"
    )
    print(
        f"[OK] HM legacy    = mean(Current) = "
        f"{meta['historical_mean_legacy_value']:.12f}"
    )

    # Snapshot hashes of model prediction columns before edit
    aligned_path = COMPARISON_DIR / "validation_predictions_aligned.csv"
    aligned = pd.read_csv(aligned_path, parse_dates=["Date", "Target_Date"])
    model_cols = [
        c for c in aligned.columns
        if c.endswith(("__optimized", "__default", "__historical"))
        or c == ZR_NAME
    ]
    before = {c: aligned[c].to_numpy(copy=True) for c in model_cols}

    if not baselines["Target_Date"].reset_index(drop=True).equals(
        aligned["Target_Date"].reset_index(drop=True)
    ):
        raise RuntimeError("Dates baselines / aligned incohérentes.")

    hm = baselines["Historical_Mean"].to_numpy(dtype=float)
    y = aligned["Actual_Return"].to_numpy(dtype=float)
    aligned[HM_NAME] = hm

    changed = [
        c for c in model_cols
        if not np.array_equal(before[c], aligned[c].to_numpy(), equal_nan=True)
    ]
    if changed:
        raise RuntimeError(
            f"Colonnes modèles altérées par erreur : {changed}"
        )
    print(f"[OK] {len(model_cols)} colonnes modèles inchangées")

    aligned.to_csv(aligned_path, index=False)
    print(f"[SAVED] {aligned_path.relative_to(ROOT)}")

    # Ranking: replace HM / Zero rows, keep optimized models intact
    optimized = pd.read_csv(
        ROOT / "results/ml/optimized/optimized_benchmark_validation.csv"
    )
    model_part = optimized[[
        "Model_Key", "Model", "Family", "MAE", "RMSE",
        "Directional_Accuracy", "R2", "Pct_Positive_Predictions",
        "Position_Changes", "Training_Time_Seconds",
        "Prediction_Time_Seconds", "Complexity", "Complexity_Unit",
    ]].copy()

    naive_rows = []
    for column, name in [
        ("Historical_Mean", HM_NAME),
        ("Zero_Return", ZR_NAME),
    ]:
        metrics = calculate_metrics(y, baselines[column].to_numpy(dtype=float))
        naive_rows.append({
            "Model_Key": column.lower(),
            "Model": name,
            "Family": "Baseline",
            **metrics,
        })
    naive_df = pd.DataFrame(naive_rows)

    ranking = pd.concat([model_part, naive_df], ignore_index=True)
    ranking = ranking.sort_values(
        ["MAE", "Model"], ascending=[True, True]
    ).reset_index(drop=True)
    ranking.insert(0, "Rank_MAE", np.arange(1, len(ranking) + 1))
    ranking["Rank_RMSE"] = ranking["RMSE"].rank(method="min").astype(int)
    ranking["Rank_DA"] = ranking["Directional_Accuracy"].rank(
        ascending=False, method="min"
    )
    ranking["Observations"] = len(y)
    ranking_path = COMPARISON_DIR / "ranking_validation.csv"
    ranking.to_csv(ranking_path, index=False)
    print(f"[SAVED] {ranking_path.relative_to(ROOT)}")

    # Diebold-Mariano vs new HM
    dm_rows = []
    for _, row in optimized.iterrows():
        preds = aligned[f"{row.Model_Key}__optimized"].to_numpy(dtype=float)
        for loss, power in [("Absolute error", 1), ("Squared error", 2)]:
            dm_rows.append({
                "Model": row.Model,
                "Version": "Optimized",
                "Reference": HM_NAME,
                "Loss": loss,
                "Observations": len(y),
                **diebold_mariano(y, preds, hm, power=power),
            })
    for key in ["ridge", "random_forest", "mlp"]:
        preds = aligned[f"{key}__historical"].to_numpy(dtype=float)
        name = {
            "ridge": "Ridge",
            "random_forest": "Random Forest",
            "mlp": "MLP",
        }[key]
        for loss, power in [("Absolute error", 1), ("Squared error", 2)]:
            dm_rows.append({
                "Model": name,
                "Version": "Historical",
                "Reference": HM_NAME,
                "Loss": loss,
                "Observations": len(y),
                **diebold_mariano(y, preds, hm, power=power),
            })
    dm_path = COMPARISON_DIR / "diebold_mariano_vs_historical_mean.csv"
    pd.DataFrame(dm_rows).to_csv(dm_path, index=False)
    print(f"[SAVED] {dm_path.relative_to(ROOT)}")

    # Regime analysis: rebuild with same model predictions + new HM
    X_train, _, _ = load_xy("train")
    X_val, y_val, _ = load_xy("validation")
    prediction_sets = {
        row.Model: (
            row.Family,
            aligned[f"{row.Model_Key}__optimized"].to_numpy(dtype=float),
        )
        for _, row in optimized.iterrows()
    }
    prediction_sets[HM_NAME] = ("Baseline", hm)
    regime_df, threshold = regime_analysis(
        X_train, X_val, y_val, prediction_sets
    )
    regime_df["Threshold_IWM_Vol_20_Train_Median"] = threshold
    regime_path = COMPARISON_DIR / "regime_analysis_validation.csv"
    regime_df.to_csv(regime_path, index=False)
    print(f"[SAVED] {regime_path.relative_to(ROOT)}")

    # Figures that display HM
    comparison_df = pd.read_csv(
        COMPARISON_DIR / "initial_vs_optimized.csv"
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    make_figures(ranking, comparison_df, y_val)
    print(f"[SAVED] figures under {FIGURES_DIR.relative_to(ROOT)}")

    # Integrity note
    note = {
        "action": (
            "Historical Mean corrected to mean(Target) on Train; "
            "comparison tables refreshed surgically"
        ),
        "historical_mean_value": meta["historical_mean_value"],
        "historical_mean_legacy_value": meta[
            "historical_mean_legacy_value"
        ],
        "models_optimized_untouched": True,
        "optuna_untouched": True,
        "test_loaded": False,
        "model_prediction_columns_checked": len(model_cols),
        "frozen_models_sha256": {
            p.name: sha256(p)
            for p in sorted((ROOT / "models/optimized").glob("*"))
            if p.is_file()
        },
    }
    note_path = COMPARISON_DIR / "historical_mean_refresh_note.json"
    note_path.write_text(
        json.dumps(note, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SAVED] {note_path.relative_to(ROOT)}")
    print("\n[SUCCES] Refresh Historical Mean terminé.")


if __name__ == "__main__":
    main()

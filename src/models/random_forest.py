
"""
D05 - RANDOM FOREST REGRESSION
B02 - IWM

*** LEGACY / HISTORIQUE (D05 v1) ***
- Uses original (unscaled) features
- Trains on Train only
- Selects hyperparameters using Validation MAE (legacy protocol)
- Does not load or use Test

Do NOT use this script's main() to select models for D06.
The frozen Optuna models live in models/optimized/.
The Train-only extension API is build_model() at the bottom of this file.
To force-run this legacy grid search:
  ALLOW_LEGACY_D05=1 python -m src.models.random_forest
  or: python -m src.models.random_forest --allow-legacy
"""

from pathlib import Path
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

LEGACY_GRID_SEARCH_ON_VALIDATION = True
LEGACY_WARNING = (
    "LEGACY D05 v1: Random Forest grid search selects hyperparameters "
    "on Validation MAE. Do not use this script to choose models for D06. "
    "Use models/optimized/random_forest.joblib from the Optuna pipeline "
    "instead. Re-run only with ALLOW_LEGACY_D05=1 or --allow-legacy."
)


def _require_legacy_opt_in():
    if (
        os.environ.get("ALLOW_LEGACY_D05") == "1"
        or "--allow-legacy" in sys.argv
    ):
        print("[WARNING]", LEGACY_WARNING)
        return
    print("[BLOCKED]", LEGACY_WARNING)
    raise SystemExit(2)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "ml_splits"
RESULTS_DIR = ROOT / "results" / "ml" / "random_forest"
MODELS_DIR = ROOT / "models"

TARGET_COL = "Target"
IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]

# Small and controlled hyperparameter grid
PARAM_GRID = [
    {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 10},
    {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 10},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 10},

    {"n_estimators": 500, "max_depth": 3, "min_samples_leaf": 5},
    {"n_estimators": 500, "max_depth": 3, "min_samples_leaf": 10},
    {"n_estimators": 500, "max_depth": 5, "min_samples_leaf": 5},
    {"n_estimators": 500, "max_depth": 5, "min_samples_leaf": 10},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 5},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 10},
]

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(DATA_DIR / "train_features.csv")
    validation = pd.read_csv(DATA_DIR / "validation_features.csv")

    print("=" * 70)
    print("D05 - RANDOM FOREST REGRESSION | B02 - IWM")
    print("=" * 70)

    print(f"[OK] Train      : {len(train)} observations")
    print(f"[OK] Validation : {len(validation)} observations")

    # Test is deliberately not loaded.

    feature_cols = [
        col for col in train.columns
        if col not in IDENTIFIER_COLS + [TARGET_COL]
    ]

    validation_features = [
        col for col in validation.columns
        if col not in IDENTIFIER_COLS + [TARGET_COL]
    ]

    if feature_cols != validation_features:
        raise ValueError("Les features Train et Validation diffèrent.")

    X_train = train[feature_cols]
    y_train = train[TARGET_COL]

    X_validation = validation[feature_cols]
    y_validation = validation[TARGET_COL]

    print(f"[OK] Features   : {len(feature_cols)}")
    print("[OK] Données originales utilisées (sans scaling)")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
        feature_cols
    )


# ============================================================
# 3. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    directional_accuracy = np.mean(
        np.sign(y_true) == np.sign(y_pred)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }


# ============================================================
# 4. TRAIN AND SELECT MODEL
# ============================================================

def train_and_evaluate(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    results = []
    trained_models = []

    print("\nEntraînement des modèles Random Forest...")
    print("-" * 70)

    for i, params in enumerate(PARAM_GRID, start=1):

        model = RandomForestRegressor(
            **params,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        results.append({
            "Model_ID": i,
            "N_Estimators": params["n_estimators"],
            "Max_Depth": (
                "None" if params["max_depth"] is None
                else params["max_depth"]
            ),
            "Min_Samples_Leaf": params["min_samples_leaf"],
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "Directional_Accuracy":
                metrics["Directional_Accuracy"],
            "Training_Time_Seconds": training_time
        })

        trained_models.append(model)

        print(
            f"Model {i:02d}/12 | "
            f"Trees={params['n_estimators']} | "
            f"Depth={params['max_depth']} | "
            f"Leaf={params['min_samples_leaf']} | "
            f"MAE={metrics['MAE']:.6f} | "
            f"RMSE={metrics['RMSE']:.6f} | "
            f"DA={metrics['Directional_Accuracy']:.2f}% | "
            f"Time={training_time:.2f}s"
        )

    results_df = pd.DataFrame(results)

    # Select best model using Validation MAE
    best_index = results_df["MAE"].idxmin()

    best_model = trained_models[best_index]
    best_row = results_df.loc[best_index]

    print("\n" + "=" * 70)
    print("MEILLEUR MODELE RANDOM FOREST")
    print("=" * 70)

    print(f"Model ID   : {int(best_row['Model_ID'])}")
    print(f"Trees      : {int(best_row['N_Estimators'])}")
    print(f"Max depth  : {best_row['Max_Depth']}")
    print(f"Min leaf   : {int(best_row['Min_Samples_Leaf'])}")
    print(f"MAE        : {best_row['MAE']:.6f}")
    print(f"RMSE       : {best_row['RMSE']:.6f}")
    print(
        f"DA         : "
        f"{best_row['Directional_Accuracy']:.2f}%"
    )

    return results_df, best_model, best_row


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(
    results_df,
    best_model,
    best_row,
    validation,
    X_validation,
    y_validation,
    feature_cols
):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save hyperparameter comparison
    comparison_path = RESULTS_DIR / "rf_comparison.csv"
    results_df.to_csv(comparison_path, index=False)

    print(f"\n[SAVED] {comparison_path}")

    # Save validation predictions
    predictions = best_model.predict(X_validation)

    predictions_df = validation[
        ["Date", "Target_Date"]
    ].copy()

    predictions_df["Actual_Return"] = y_validation.to_numpy()
    predictions_df["Predicted_Return"] = predictions
    predictions_df["Actual_Direction"] = np.sign(
        y_validation.to_numpy()
    )
    predictions_df["Predicted_Direction"] = np.sign(
        predictions
    )

    predictions_path = (
        RESULTS_DIR / "rf_validation_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    print(f"[SAVED] {predictions_path}")

    # Save selected model
    model_path = MODELS_DIR / "random_forest_best.joblib"
    joblib.dump(best_model, model_path)

    print(f"[SAVED] {model_path}")

    # Save feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": best_model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance_path = RESULTS_DIR / "rf_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    print(f"[SAVED] {importance_path}")

    # Save metadata
    metadata = {
        "model": "Random Forest Regressor",
        "selection_metric": "Validation MAE",
        "best_model_id": int(best_row["Model_ID"]),
        "best_parameters": {
            "n_estimators": int(best_row["N_Estimators"]),
            "max_depth": (
                None if best_row["Max_Depth"] == "None"
                else int(best_row["Max_Depth"])
            ),
            "min_samples_leaf": int(
                best_row["Min_Samples_Leaf"]
            ),
            "random_state": RANDOM_STATE
        },
        "number_of_features": len(feature_cols),
        "features": feature_cols,
        "scaling": "Not required for tree-based models",
        "test_used_for_selection": False
    }

    metadata_path = RESULTS_DIR / "rf_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"[SAVED] {metadata_path}")


# ============================================================
# 6. MAIN
# ============================================================

def main():
    _require_legacy_opt_in()

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
        feature_cols
    ) = load_data()

    results_df, best_model, best_row = train_and_evaluate(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    save_results(
        results_df,
        best_model,
        best_row,
        validation,
        X_validation,
        y_validation,
        feature_cols
    )

    print("\n" + "=" * 70)
    print("RESUME FINAL - RANDOM FOREST")
    print("=" * 70)

    print(f"Models tested : {len(PARAM_GRID)}")
    print(f"Best Model ID : {int(best_row['Model_ID'])}")
    print(f"Best MAE      : {best_row['MAE']:.6f}")
    print("Selection     : Validation MAE")
    print("Test dataset  : NOT USED")

    print("\n[SUCCES] Random Forest terminé.")


# ============================================================
# 7. D05 BENCHMARK EXTENSION (11 models + Optuna)
# ============================================================
# Used by src/benchmark_d05.py and src/optimization/. main() above is
# unchanged.

KEY = "random_forest"
NAME = "Random Forest"
FAMILY = "Machine Learning"
DEFAULT_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
}
HISTORICAL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "min_samples_leaf": 5,
}


def build_model(params, seed=RANDOM_STATE):
    return RandomForestRegressor(**params, random_state=seed, n_jobs=-1)


if __name__ == "__main__":
    main()

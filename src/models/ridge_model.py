
"""
D05 - RIDGE REGRESSION
B02 - IWM

*** LEGACY / HISTORIQUE (D05 v1) ***
Hyperparameter selection in main():
- Train: fit models
- Validation: select best alpha
- Test: not used at this stage

Do NOT use this script's main() to select models for D06.
The frozen Optuna models live in models/optimized/.
The Train-only extension API is build_model() at the bottom of this file.
To force-run this legacy grid search:
  ALLOW_LEGACY_D05=1 python -m src.models.ridge_model
  or: python -m src.models.ridge_model --allow-legacy
"""

from pathlib import Path
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

LEGACY_GRID_SEARCH_ON_VALIDATION = True
LEGACY_WARNING = (
    "LEGACY D05 v1: Ridge grid search selects alpha on Validation MAE. "
    "Do not use this script to choose models for D06. "
    "Use models/optimized/ridge.joblib from the Optuna pipeline instead. "
    "Re-run only with ALLOW_LEGACY_D05=1 or --allow-legacy."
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

DATA_DIR = ROOT / "data" / "processed" / "ml_ready"
RESULTS_DIR = ROOT / "results" / "ml" / "ridge"
MODELS_DIR = ROOT / "models"

TARGET_COL = "Target"

IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]

# Candidate regularization strengths
ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(DATA_DIR / "train_ml.csv")
    validation = pd.read_csv(DATA_DIR / "validation_ml.csv")

    print("=" * 65)
    print("D05 - RIDGE REGRESSION | B02 - IWM")
    print("=" * 65)

    print(f"[OK] Train      : {len(train)} observations")
    print(f"[OK] Validation : {len(validation)} observations")

    # Test is deliberately not loaded here.

    feature_cols = [
        col for col in train.columns
        if col not in IDENTIFIER_COLS + [TARGET_COL]
    ]

    X_train = train[feature_cols]
    y_train = train[TARGET_COL]

    X_validation = validation[feature_cols]
    y_validation = validation[TARGET_COL]

    if feature_cols != [
        col for col in validation.columns
        if col not in IDENTIFIER_COLS + [TARGET_COL]
    ]:
        raise ValueError("Les features Train et Validation diffèrent.")

    print(f"\n[OK] Nombre de features : {len(feature_cols)}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
        feature_cols
    )


# ============================================================
# 3. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    directional_accuracy = np.mean(
        np.sign(y_true) == np.sign(y_pred)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }


# ============================================================
# 4. TRAIN AND COMPARE RIDGE MODELS
# ============================================================

def train_and_evaluate(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    results = []
    trained_models = {}

    print("\nEntraînement des modèles Ridge...")
    print("-" * 65)

    for alpha in ALPHAS:

        model = Ridge(alpha=alpha)

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        results.append({
            "Alpha": alpha,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "Directional_Accuracy":
                metrics["Directional_Accuracy"],
            "Training_Time_Seconds": training_time
        })

        trained_models[alpha] = model

        print(
            f"Alpha={alpha:<8} | "
            f"MAE={metrics['MAE']:.6f} | "
            f"RMSE={metrics['RMSE']:.6f} | "
            f"DA={metrics['Directional_Accuracy']:.2f}% | "
            f"Time={training_time:.4f}s"
        )

    results_df = pd.DataFrame(results)

    # Select alpha using Validation MAE
    best_row = results_df.loc[
        results_df["MAE"].idxmin()
    ]

    best_alpha = float(best_row["Alpha"])
    best_model = trained_models[best_alpha]

    print("\n" + "=" * 65)
    print("MEILLEUR MODELE RIDGE")
    print("=" * 65)

    print(f"Best alpha : {best_alpha}")
    print(f"MAE        : {best_row['MAE']:.6f}")
    print(f"RMSE       : {best_row['RMSE']:.6f}")
    print(
        f"DA         : "
        f"{best_row['Directional_Accuracy']:.2f}%"
    )

    return results_df, best_model, best_alpha


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(
    results_df,
    best_model,
    best_alpha,
    validation,
    X_validation,
    y_validation,
    feature_cols
):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save comparison of all alpha values
    results_path = RESULTS_DIR / "ridge_comparison.csv"
    results_df.to_csv(results_path, index=False)

    print(f"\n[SAVED] {results_path}")

    # Save predictions from the selected model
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
        RESULTS_DIR / "ridge_validation_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    print(f"[SAVED] {predictions_path}")

    # Save the selected model
    model_path = MODELS_DIR / "ridge_best.joblib"
    joblib.dump(best_model, model_path)

    print(f"[SAVED] {model_path}")

    # Save model information
    metadata = {
        "model": "Ridge Regression",
        "best_alpha": best_alpha,
        "selection_metric": "Validation MAE",
        "number_of_features": len(feature_cols),
        "features": feature_cols,
        "test_used_for_selection": False
    }

    metadata_path = RESULTS_DIR / "ridge_metadata.json"

    import json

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

    results_df, best_model, best_alpha = train_and_evaluate(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    save_results(
        results_df,
        best_model,
        best_alpha,
        validation,
        X_validation,
        y_validation,
        feature_cols
    )

    print("\n" + "=" * 65)
    print("RESUME FINAL - RIDGE")
    print("=" * 65)

    print(f"Models tested : {len(ALPHAS)}")
    print(f"Best alpha    : {best_alpha}")
    print("Selection     : Validation MAE")
    print("Test dataset  : NOT USED")

    print("\n[SUCCES] Ridge Regression terminé.")


# ============================================================
# 7. D05 BENCHMARK EXTENSION (11 models + Optuna)
# ============================================================
# Used by src/benchmark_d05.py and src/optimization/. main() above is
# unchanged. The Pipeline fits the scaler on the training data of each
# fit (raw features from ml_splits), which reproduces ml_ready on Train.

KEY = "ridge"
NAME = "Ridge"
FAMILY = "Linear"
DEFAULT_PARAMS = {"alpha": 1.0}
HISTORICAL_PARAMS = {"alpha": 1000.0}


def build_model(params, seed=42):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"]))


if __name__ == "__main__":
    main()

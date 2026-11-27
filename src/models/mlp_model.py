
"""
D05 - MULTI-LAYER PERCEPTRON (MLP)
B02 - IWM

- Uses standardized features
- StandardScaler was fitted on Train only
- Trains on Train only
- Selects hyperparameters using Validation MAE
- Does not load or use Test
"""

from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "ml_ready"
RESULTS_DIR = ROOT / "results" / "ml" / "mlp"
MODELS_DIR = ROOT / "models"

TARGET_COL = "Target"
IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]

RANDOM_STATE = 42

PARAM_GRID = [
    {"hidden_layer_sizes": (32,), "alpha": 0.0001},
    {"hidden_layer_sizes": (32,), "alpha": 0.01},
    {"hidden_layer_sizes": (64,), "alpha": 0.0001},
    {"hidden_layer_sizes": (64,), "alpha": 0.01},
    {"hidden_layer_sizes": (64, 32), "alpha": 0.0001},
    {"hidden_layer_sizes": (64, 32), "alpha": 0.01},
]


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(DATA_DIR / "train_ml.csv")
    validation = pd.read_csv(DATA_DIR / "validation_ml.csv")

    print("=" * 70)
    print("D05 - MLP REGRESSION | B02 - IWM")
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
    print("[OK] Données normalisées utilisées")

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
# 4. TRAIN AND EVALUATE
# ============================================================

def train_and_evaluate(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    results = []
    trained_models = []

    print("\nEntraînement des modèles MLP...")
    print("-" * 70)

    for i, params in enumerate(PARAM_GRID, start=1):

        model = MLPRegressor(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            activation="relu",
            solver="adam",
            alpha=params["alpha"],
            learning_rate_init=0.001,
            max_iter=500,
            tol=1e-5,
            early_stopping=False,
            random_state=RANDOM_STATE
        )

        start_time = time.perf_counter()

        # Capture convergence warnings for reporting
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)

            model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        convergence_warning = any(
            issubclass(w.category, ConvergenceWarning)
            for w in caught
        )

        results.append({
            "Model_ID": i,
            "Hidden_Layers": str(params["hidden_layer_sizes"]),
            "Alpha": params["alpha"],
            "Iterations": model.n_iter_,
            "Converged": not convergence_warning,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "Directional_Accuracy":
                metrics["Directional_Accuracy"],
            "Training_Time_Seconds": training_time
        })

        trained_models.append(model)

        status = (
            "CONVERGED" if not convergence_warning
            else "MAX_ITER/WARNING"
        )

        print(
            f"Model {i:02d}/06 | "
            f"Layers={params['hidden_layer_sizes']} | "
            f"Alpha={params['alpha']} | "
            f"Iterations={model.n_iter_} | "
            f"MAE={metrics['MAE']:.6f} | "
            f"RMSE={metrics['RMSE']:.6f} | "
            f"DA={metrics['Directional_Accuracy']:.2f}% | "
            f"Time={training_time:.2f}s | "
            f"{status}"
        )

    results_df = pd.DataFrame(results)

    # Select using Validation MAE
    best_index = results_df["MAE"].idxmin()

    best_model = trained_models[best_index]
    best_row = results_df.loc[best_index]

    print("\n" + "=" * 70)
    print("MEILLEUR MODELE MLP")
    print("=" * 70)

    print(f"Model ID   : {int(best_row['Model_ID'])}")
    print(f"Layers     : {best_row['Hidden_Layers']}")
    print(f"Alpha      : {best_row['Alpha']}")
    print(f"Iterations : {int(best_row['Iterations'])}")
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

    # Save model comparison
    comparison_path = RESULTS_DIR / "mlp_comparison.csv"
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
        RESULTS_DIR / "mlp_validation_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    print(f"[SAVED] {predictions_path}")

    # Save best model
    model_path = MODELS_DIR / "mlp_best.joblib"
    joblib.dump(best_model, model_path)

    print(f"[SAVED] {model_path}")

    # Save metadata
    metadata = {
        "model": "MLPRegressor",
        "selection_metric": "Validation MAE",
        "best_model_id": int(best_row["Model_ID"]),
        "best_hidden_layers": best_row["Hidden_Layers"],
        "best_alpha": float(best_row["Alpha"]),
        "activation": "relu",
        "solver": "adam",
        "learning_rate_init": 0.001,
        "max_iter": 500,
        "early_stopping": False,
        "number_of_features": len(feature_cols),
        "features": feature_cols,
        "scaler": "StandardScaler fitted on Train only",
        "test_used_for_selection": False
    }

    metadata_path = RESULTS_DIR / "mlp_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"[SAVED] {metadata_path}")


# ============================================================
# 6. MAIN
# ============================================================

def main():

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
    print("RESUME FINAL - MLP")
    print("=" * 70)

    print(f"Models tested : {len(PARAM_GRID)}")
    print(f"Best Model ID : {int(best_row['Model_ID'])}")
    print(f"Best MAE      : {best_row['MAE']:.6f}")
    print("Selection     : Validation MAE")
    print("Test dataset  : NOT USED")

    print("\n[SUCCES] MLP terminé.")


if __name__ == "__main__":
    main()

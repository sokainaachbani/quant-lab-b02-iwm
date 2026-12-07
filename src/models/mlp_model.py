"""
D05 - MLP REGRESSION (PYTORCH)
B02 - IWM

*** LEGACY / HISTORIQUE (D05 v1) ***
- Built with PyTorch (torch.nn) per project specification
- Uses StandardScaler-normalized features (fitted on Train only)
- Trains on Train only; early stopping monitored on Validation (legacy)
- Selects hyperparameters using Validation MAE (legacy)
- Does not load or use Test

Do NOT use this script's main() to select models for D06.
The frozen Optuna models live in models/optimized/.
The Train-only extension API is build_model() at the bottom of this file
(see src/models/torch_models.py for early stopping on Train only).
To force-run this legacy grid search:
  ALLOW_LEGACY_D05=1 python -m src.models.mlp_model
  or: python -m src.models.mlp_model --allow-legacy
"""

from pathlib import Path
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error

LEGACY_GRID_SEARCH_ON_VALIDATION = True
LEGACY_WARNING = (
    "LEGACY D05 v1: MLP early stopping and hyperparameter selection use "
    "Validation. Do not use this script to choose models for D06. "
    "Use models/optimized/mlp.pt from the Optuna / torch_models pipeline "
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

DATA_DIR = ROOT / "data" / "processed" / "ml_ready"
RESULTS_DIR = ROOT / "results" / "ml" / "mlp"
MODELS_DIR = ROOT / "models"

TARGET_COL = "Target"
IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]

PARAM_GRID = [
    {"hidden_layers": (32,), "alpha": 0.0001},
    {"hidden_layers": (32,), "alpha": 0.01},
    {"hidden_layers": (64,), "alpha": 0.0001},
    {"hidden_layers": (64,), "alpha": 0.01},
    {"hidden_layers": (64, 32), "alpha": 0.0001},
    {"hidden_layers": (64, 32), "alpha": 0.01},
]

RANDOM_STATE = 42
MAX_EPOCHS = 300
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20
MIN_DELTA = 1e-6


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 2. PYTORCH MLP ARCHITECTURE
# ============================================================

class MLPRegressorTorch(nn.Module):
    def __init__(self, input_dim, hidden_layers):
        super().__init__()
        layers = []
        in_features = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            in_features = h
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():
    train = pd.read_csv(DATA_DIR / "train_ml.csv")
    validation = pd.read_csv(DATA_DIR / "validation_ml.csv")

    print("=" * 70)
    print("D05 - MLP REGRESSION (PYTORCH) | B02 - IWM")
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

    X_train = train[feature_cols].to_numpy(dtype=np.float32)
    y_train = train[TARGET_COL].to_numpy(dtype=np.float32)

    X_validation = validation[feature_cols].to_numpy(dtype=np.float32)
    y_validation = validation[TARGET_COL].to_numpy(dtype=np.float32)

    print(f"[OK] Features   : {len(feature_cols)}")
    print("[OK] Données normalisées utilisées (PyTorch Tensor)")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
        feature_cols,
    )


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    directional_accuracy = np.mean(np.sign(y_true) == np.sign(y_pred)) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Directional_Accuracy": float(directional_accuracy),
    }


# ============================================================
# 5. TRAIN AND SELECT MODEL
# ============================================================

def train_single_mlp(X_train, y_train, X_validation, y_validation, hidden_layers, alpha):
    set_seed(RANDOM_STATE)
    device = torch.device("cpu")

    model = MLPRegressorTorch(X_train.shape[1], hidden_layers).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=alpha,
    )

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    X_val_t = torch.tensor(X_validation, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_validation, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    patience_counter = 0
    epochs_run = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).item())

        epochs_run = epoch

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, epochs_run, best_epoch


def train_and_evaluate(X_train, y_train, X_validation, y_validation):
    results = []
    trained_models = []

    print("\nEntraînement des modèles MLP (PyTorch)...")
    print("-" * 70)

    X_val_tensor = torch.tensor(X_validation, dtype=torch.float32)

    for i, params in enumerate(PARAM_GRID, start=1):
        start_time = time.perf_counter()

        model, epochs_run, best_epoch = train_single_mlp(
            X_train,
            y_train,
            X_validation,
            y_validation,
            params["hidden_layers"],
            params["alpha"],
        )

        training_time = time.perf_counter() - start_time
        n_params = count_params(model)

        model.eval()
        with torch.no_grad():
            predictions = model(X_val_tensor).numpy()

        metrics = calculate_metrics(y_validation, predictions)

        results.append({
            "Model_ID": i,
            "Hidden_Layers": str(params["hidden_layers"]),
            "Alpha": params["alpha"],
            "Params": n_params,
            "Iterations": epochs_run,
            "Epochs_Run": epochs_run,
            "Best_Epoch": best_epoch,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "Directional_Accuracy": metrics["Directional_Accuracy"],
            "Training_Time_Seconds": training_time,
        })

        trained_models.append(model)

        print(
            f"Model {i:02d}/{len(PARAM_GRID):02d} | "
            f"Layers={params['hidden_layers']} | "
            f"Alpha={params['alpha']} | "
            f"Params={n_params} | "
            f"BestEp={best_epoch}/{epochs_run} | "
            f"MAE={metrics['MAE']:.6f} | "
            f"RMSE={metrics['RMSE']:.6f} | "
            f"DA={metrics['Directional_Accuracy']:.2f}% | "
            f"Time={training_time:.2f}s"
        )

    results_df = pd.DataFrame(results)

    # Select the best model using Validation MAE
    best_index = results_df["MAE"].idxmin()
    best_model = trained_models[int(best_index)]
    best_row = results_df.loc[best_index]

    print("\n" + "=" * 70)
    print("MEILLEUR MODELE MLP (PYTORCH)")
    print("=" * 70)
    print(f"Model ID   : {int(best_row['Model_ID'])}")
    print(f"Layers     : {best_row['Hidden_Layers']}")
    print(f"Alpha      : {best_row['Alpha']}")
    print(f"Params     : {int(best_row['Params'])}")
    print(f"Epochs run : {int(best_row['Epochs_Run'])}")
    print(f"Best epoch : {int(best_row['Best_Epoch'])}")
    print(f"MAE        : {best_row['MAE']:.6f}")
    print(f"RMSE       : {best_row['RMSE']:.6f}")
    print(f"DA         : {best_row['Directional_Accuracy']:.2f}%")

    return results_df, best_model, best_row


# ============================================================
# 6. SAVE RESULTS
# ============================================================

def save_results(
    results_df,
    best_model,
    best_row,
    validation,
    X_validation,
    y_validation,
    feature_cols,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_path = RESULTS_DIR / "mlp_comparison.csv"
    results_df.to_csv(comparison_path, index=False)
    print(f"\n[SAVED] {comparison_path}")

    best_model.eval()
    with torch.no_grad():
        predictions = best_model(
            torch.tensor(X_validation, dtype=torch.float32)
        ).numpy()

    predictions_df = validation[["Date", "Target_Date"]].copy()
    predictions_df["Actual_Return"] = y_validation
    predictions_df["Predicted_Return"] = predictions
    predictions_df["Actual_Direction"] = np.sign(y_validation)
    predictions_df["Predicted_Direction"] = np.sign(predictions)

    predictions_path = RESULTS_DIR / "mlp_validation_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"[SAVED] {predictions_path}")

    model_path = MODELS_DIR / "mlp_best.pt"
    torch.save(best_model.state_dict(), model_path)
    print(f"[SAVED] {model_path}")

    best_params = PARAM_GRID[int(best_row["Model_ID"]) - 1]

    metadata = {
        "model": "MLP Regressor (PyTorch)",
        "framework": f"PyTorch {torch.__version__}",
        "hyperparameter_selection_metric": "Validation MAE",
        "early_stopping_metric": "Validation MSE",
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "max_epochs": MAX_EPOCHS,
        "best_model_id": int(best_row["Model_ID"]),
        "best_parameters": {
            "hidden_layers": list(best_params["hidden_layers"]),
            "alpha_weight_decay": best_params["alpha"],
            "trainable_parameters": int(best_row["Params"]),
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs_run": int(best_row["Epochs_Run"]),
            "best_epoch": int(best_row["Best_Epoch"]),
            "random_state": RANDOM_STATE,
        },
        "number_of_features": len(feature_cols),
        "features": feature_cols,
        "scaling": "StandardScaler fitted on Train only",
        "test_loaded_or_used": False,
    }

    metadata_path = RESULTS_DIR / "mlp_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"[SAVED] {metadata_path}")


# ============================================================
# 7. MAIN
# ============================================================

def main():
    _require_legacy_opt_in()

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
        feature_cols,
    ) = load_data()

    results_df, best_model, best_row = train_and_evaluate(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    save_results(
        results_df,
        best_model,
        best_row,
        validation,
        X_validation,
        y_validation,
        feature_cols,
    )

    print("\n" + "=" * 70)
    print("RESUME FINAL - MLP (PYTORCH)")
    print("=" * 70)
    print(f"Models tested : {len(PARAM_GRID)}")
    print(f"Best Model ID : {int(best_row['Model_ID'])}")
    print(f"Best MAE      : {best_row['MAE']:.6f}")
    print("Early stopping: Validation MSE (best state restored)")
    print("Selection     : Validation MAE")
    print("Test dataset  : NOT USED")
    print("\n[SUCCES] MLP PyTorch terminé.")


# ============================================================
# 8. D05 BENCHMARK EXTENSION (11 models + Optuna)
# ============================================================
# Used by src/benchmark_d05.py and src/optimization/. main() above is
# unchanged. The benchmark version reuses MLPRegressorTorch but never
# looks at Validation during training: early stopping is monitored on
# the last 15 % of the training samples (see src/models/torch_models.py).

KEY = "mlp"
NAME = "MLP"
FAMILY = "Deep Learning"
DEFAULT_PARAMS = {
    "hidden_layers": "64",
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 64,
}
HISTORICAL_PARAMS = {
    "hidden_layers": "32",
    "learning_rate": LEARNING_RATE,
    "weight_decay": 0.01,
    "batch_size": BATCH_SIZE,
}


def build_model(params, seed=RANDOM_STATE):
    from src.models.torch_models import TorchMLPRegressor

    return TorchMLPRegressor(params, seed=seed)


if __name__ == "__main__":
    main()
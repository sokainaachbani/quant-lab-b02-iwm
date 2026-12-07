"""
D05 - Shared ML utilities
B02 - IWM

Common building blocks for the D05 benchmark (11 models + Optuna):
- Loading of Train / Validation features (raw, unscaled).
  Scaling is always fitted inside each model on its own training data.
- Evaluation metrics (MAE, RMSE, Directional Accuracy, R², turnover).
- Seeds (Python, NumPy, PyTorch).
- Standard dated prediction format.

The Test split is protected: it can only be loaded with allow_test=True.
"""

from pathlib import Path
import json
import os
import platform
import random

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]

FEATURES_DIR = ROOT / "data" / "processed" / "ml_splits"

TARGET_COL = "Target"
IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]

RANDOM_STATE = 42

SPLITS = ("train", "validation", "test")


# ============================================================
# 1. DATA
# ============================================================

def load_features(split, allow_test=False):
    """
    Load one split of the raw (unscaled) feature dataset.
    """

    if split not in SPLITS:
        raise ValueError(f"Split inconnu : {split}")

    if split == "test" and not allow_test:
        raise PermissionError(
            "Le jeu Test est réservé à l'évaluation finale (allow_test=True)."
        )

    df = pd.read_csv(
        FEATURES_DIR / f"{split}_features.csv",
        parse_dates=["Date", "Target_Date"],
    )

    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError(f"Dates dupliquées dans {split}.")

    if not (df["Target_Date"] > df["Date"]).all():
        raise ValueError(f"Target_Date incorrect dans {split}.")

    return df


def get_feature_cols(df):
    return [
        col for col in df.columns
        if col not in IDENTIFIER_COLS + [TARGET_COL]
    ]


def load_xy(split, allow_test=False):
    """
    Return X (DataFrame indexed by decision Date), y (Series) and the
    Date / Target_Date metadata of a split.
    """

    df = load_features(split, allow_test=allow_test)
    feature_cols = get_feature_cols(df)

    X = df.set_index("Date")[feature_cols]
    y = pd.Series(df[TARGET_COL].to_numpy(), index=X.index, name=TARGET_COL)
    meta = df[["Date", "Target_Date"]].copy()

    return X, y, meta


# ============================================================
# 2. METRICS
# ============================================================

def position_changes(y_pred):
    """
    Number of switches of the Long/Cash signal (Long if prediction > 0).
    Used as a turnover proxy.
    """

    positions = (np.asarray(y_pred, dtype=float) > 0).astype(int)

    if len(positions) < 2:
        return 0

    return int(np.abs(np.diff(positions)).sum())


def calculate_metrics(y_true, y_pred):
    """
    Regression and directional metrics.

    Directional Accuracy follows the convention of the historical D05
    scripts: mean(sign(actual) == sign(predicted)) * 100.
    It is NaN for a constant zero forecast (no direction).
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Dimensions incohérentes entre y_true et y_pred.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Prédictions non finies.")

    if np.all(y_pred == 0):
        directional_accuracy = np.nan
    else:
        directional_accuracy = float(
            np.mean(np.sign(y_true) == np.sign(y_pred)) * 100
        )

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "Directional_Accuracy": directional_accuracy,
        "R2": float(r2_score(y_true, y_pred)),
        "Pct_Positive_Predictions": float(np.mean(y_pred > 0) * 100),
        "Position_Changes": position_changes(y_pred),
    }


def diebold_mariano(y_true, pred_model, pred_reference, power=1):
    """
    Diebold-Mariano test (one-step-ahead forecasts) with the
    Harvey-Leybourne-Newbold small-sample correction.

    Loss = |error| ** power. Negative statistic: the model has a lower
    loss than the reference. Two-sided p-value (Student t, n-1 df).
    """

    from scipy import stats

    y_true = np.asarray(y_true, dtype=float)
    loss_model = np.abs(y_true - np.asarray(pred_model, dtype=float)) ** power
    loss_ref = np.abs(y_true - np.asarray(pred_reference, dtype=float)) ** power
    d = loss_model - loss_ref

    n = len(d)
    variance = np.var(d, ddof=0) / n

    if variance == 0:
        return {"DM_Statistic": np.nan, "P_Value": np.nan, "Mean_Loss_Diff": 0.0}

    statistic = d.mean() / np.sqrt(variance) * np.sqrt((n - 1) / n)
    p_value = 2 * stats.t.sf(np.abs(statistic), df=n - 1)

    return {
        "DM_Statistic": float(statistic),
        "P_Value": float(p_value),
        "Mean_Loss_Diff": float(d.mean()),
    }


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def library_versions():
    import importlib

    versions = {"python": platform.python_version()}

    for module in [
        "numpy", "pandas", "sklearn", "torch",
        "xgboost", "optuna", "joblib", "matplotlib",
    ]:
        try:
            versions[module] = importlib.import_module(module).__version__
        except ImportError:
            versions[module] = "not installed"

    return versions


# ============================================================
# 4. PREDICTIONS AND EXPORT
# ============================================================

def predictions_frame(meta, y_true, y_pred):
    """
    Dated predictions, same layout as the historical D05 files.
    """

    out = meta[["Date", "Target_Date"]].reset_index(drop=True).copy()
    out["Actual_Return"] = np.asarray(y_true, dtype=float)
    out["Predicted_Return"] = np.asarray(y_pred, dtype=float)
    out["Actual_Direction"] = np.sign(out["Actual_Return"])
    out["Predicted_Direction"] = np.sign(out["Predicted_Return"])

    return out


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False, default=str)

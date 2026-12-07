"""
D05 - Baseline Models
B02 - IWM

Evaluation on Validation only.
The Test dataset is intentionally not loaded.

Historical Mean (post-audit clarification):
- Canonical definition: mean(Target) computed on Train only.
  Target is IWM_Return(t+1), i.e. the quantity being forecast.
- Legacy definition (pre-audit): mean(IWM_Return_Current) on Train.
  Archived under results/ml/baselines/archive_mean_current_return/
  and also exported as column Historical_Mean_Legacy_Current_Return
  for transparency.
"""

from pathlib import Path
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/ml_splits/train_features.csv"
VAL_PATH = ROOT / "data/processed/ml_splits/validation_features.csv"

OUTPUT_DIR = ROOT / "results/ml/baselines"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CURRENT_RETURN = "IWM_Return_Current"
TARGET = "Target"


# ============================================================
# 2. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Directional Accuracy
    da = np.mean(
        np.sign(y_true) == np.sign(y_pred)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "DA": da
    }


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(TRAIN_PATH, parse_dates=["Date"])
    validation = pd.read_csv(VAL_PATH, parse_dates=["Date"])

    required_columns = [
        "Date",
        CURRENT_RETURN,
        TARGET
    ]

    for name, df in [
        ("Train", train),
        ("Validation", validation)
    ]:

        missing = set(required_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: missing columns {missing}"
            )

        if df[required_columns].isna().any().any():
            raise ValueError(
                f"{name}: missing values detected"
            )

        if not np.isfinite(
            df[[CURRENT_RETURN, TARGET]].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}: infinite or invalid numerical values"
            )

    train = train.sort_values("Date").reset_index(drop=True)
    validation = validation.sort_values("Date").reset_index(drop=True)

    if train["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected in Train.")

    if validation["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected in Validation.")

    if train["Date"].max() >= validation["Date"].min():
        raise ValueError("Train and Validation are not chronologically separated.")

    return train, validation


# ============================================================
# 4. BUILD BASELINE PREDICTIONS
# ============================================================

def build_predictions(train, validation):

    y_true = validation[TARGET].to_numpy(dtype=float)

    # Actual IWM returns known on each validation date
    current_returns = validation[
        CURRENT_RETURN
    ].to_numpy(dtype=float)

    # Baseline 1: Zero Return
    zero_predictions = np.zeros(len(validation))

    # Baseline 2: Historical Mean (canonical) = mean of the forecasting
    # target on Train only.
    historical_mean = float(train[TARGET].mean())

    historical_predictions = np.full(
        len(validation),
        historical_mean
    )

    # Legacy Historical Mean (pre-audit): mean of contemporaneous returns.
    # Kept for comparison with archived D05 artefacts; not the reference
    # used by the post-audit ranking / Diebold-Mariano tables.
    historical_mean_legacy = float(train[CURRENT_RETURN].mean())
    historical_predictions_legacy = np.full(
        len(validation),
        historical_mean_legacy
    )

    # Baseline 3: Last Return
    last_predictions = current_returns.copy()

    # Combine Train and Validation chronologically.
    # This allows rolling windows to use historical Train
    # observations at the beginning of Validation.
    combined = pd.concat(
        [
            train[["Date", CURRENT_RETURN]],
            validation[["Date", CURRENT_RETURN]]
        ],
        ignore_index=True
    ).sort_values("Date").reset_index(drop=True)

    # Rolling means include the current known return.
    combined["Rolling_Mean_5"] = (
        combined[CURRENT_RETURN]
        .rolling(window=5, min_periods=5)
        .mean()
    )

    combined["Rolling_Mean_20"] = (
        combined[CURRENT_RETURN]
        .rolling(window=20, min_periods=20)
        .mean()
    )

    # Retrieve only the rolling values corresponding
    # to Validation dates.
    rolling_validation = validation[
        ["Date"]
    ].merge(
        combined[
            ["Date", "Rolling_Mean_5", "Rolling_Mean_20"]
        ],
        on="Date",
        how="left",
        validate="one_to_one"
    )

    predictions = pd.DataFrame({

        "Date": validation["Date"],

        "Target_Date": (
            validation["Target_Date"]
            if "Target_Date" in validation.columns
            else pd.NaT
        ),

        "Actual_Return": y_true,

        "Zero_Return": zero_predictions,

        "Historical_Mean": historical_predictions,

        "Historical_Mean_Legacy_Current_Return": (
            historical_predictions_legacy
        ),

        "Last_Return": last_predictions,

        "Rolling_Mean_5": rolling_validation[
            "Rolling_Mean_5"
        ].to_numpy(),

        "Rolling_Mean_20": rolling_validation[
            "Rolling_Mean_20"
        ].to_numpy()
    })

    if predictions.isna().any().any():
        raise ValueError(
            "Missing predictions detected. Check rolling windows and dates."
        )

    meta = {
        "historical_mean_definition": "mean(Target) on Train only",
        "historical_mean_value": historical_mean,
        "historical_mean_legacy_definition": (
            "mean(IWM_Return_Current) on Train only"
        ),
        "historical_mean_legacy_value": historical_mean_legacy,
        "absolute_difference": abs(
            historical_mean - historical_mean_legacy
        ),
        "archive": (
            "results/ml/baselines/archive_mean_current_return/"
        ),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    return predictions, historical_mean, historical_mean_legacy, meta


# ============================================================
# 5. EVALUATION
# ============================================================

def evaluate_predictions(predictions):

    y_true = predictions["Actual_Return"].to_numpy()

    models = [
        "Zero_Return",
        "Historical_Mean",
        "Historical_Mean_Legacy_Current_Return",
        "Last_Return",
        "Rolling_Mean_5",
        "Rolling_Mean_20"
    ]

    results = []

    for model_name in models:

        start_time = time.perf_counter()

        y_pred = predictions[model_name].to_numpy()

        metrics = calculate_metrics(y_true, y_pred)

        elapsed = time.perf_counter() - start_time

        results.append({

            "Model": model_name,

            "Observations": len(y_true),

            "MAE": metrics["MAE"],

            "RMSE": metrics["RMSE"],

            "DA": metrics["DA"],

            "Time_Seconds": elapsed

        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "RMSE"
    ).reset_index(drop=True)

    return results_df


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("D05 - BASELINE MODELS | B02 - IWM")
    print("=" * 70)

    # Load Train and Validation only
    train, validation = load_data()

    print(f"[OK] Train      : {len(train)} observations")
    print(f"[OK] Validation : {len(validation)} observations")

    # Build predictions
    (
        predictions,
        historical_mean,
        historical_mean_legacy,
        meta,
    ) = build_predictions(
        train,
        validation
    )

    print(
        f"\nHistorical Mean (canonical, mean Target): "
        f"{historical_mean:.12f}"
    )
    print(
        f"Historical Mean (legacy, mean Current):   "
        f"{historical_mean_legacy:.12f}"
    )
    print(
        f"|difference|: "
        f"{abs(historical_mean - historical_mean_legacy):.12e}"
    )

    # Evaluate models
    results = evaluate_predictions(predictions)

    # Export results
    comparison_path = (
        OUTPUT_DIR / "baselines_comparison.csv"
    )

    predictions_path = (
        OUTPUT_DIR / "baselines_validation_predictions.csv"
    )

    metadata_path = (
        OUTPUT_DIR / "historical_mean_definition.json"
    )

    results.to_csv(comparison_path, index=False)

    predictions.to_csv(predictions_path, index=False)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)

    # Display results
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON - VALIDATION")
    print("=" * 70)

    print(
        results.to_string(
            index=False,
            formatters={
                "MAE": "{:.6f}".format,
                "RMSE": "{:.6f}".format,
                "DA": "{:.2f}%".format,
                "Time_Seconds": "{:.6f}".format
            }
        )
    )

    print("\n" + "=" * 70)
    print("EXPORTED FILES")
    print("=" * 70)

    print(f"[OK] {comparison_path}")
    print(f"[OK] {predictions_path}")
    print(f"[OK] {metadata_path}")
    print(
        "[OK] Legacy archive: "
        "results/ml/baselines/archive_mean_current_return/"
    )

    print("\n[OK] Baseline evaluation completed successfully.")


if __name__ == "__main__":
    main()

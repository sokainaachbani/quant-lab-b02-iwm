
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# D05 - GLOBAL MODEL COMPARISON
# B02 - IWM
# Compare ARIMA, ML models and baselines on common dates.
# Validation only: Test remains untouched.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "ARIMA(0,0,1)": (
        "reports/econometrics/results/arima_validation_forecasts.csv",
        "arima",
    ),
    "Ridge": (
        "results/ml/ridge/ridge_validation_predictions.csv",
        "ml",
    ),
    "Random Forest": (
        "results/ml/random_forest/rf_validation_predictions.csv",
        "ml",
    ),
    "MLP": (
        "results/ml/mlp/mlp_validation_predictions.csv",
        "ml",
    ),
    "Baselines": (
        "results/ml/baselines/baselines_validation_predictions.csv",
        "baseline",
    ),
}


def calculate_metrics(actual, predicted):
    """Calculate regression and directional metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    # Directional accuracy is not meaningful for a constant zero forecast.
    if np.all(predicted == 0):
        directional_accuracy = np.nan
    else:
        directional_accuracy = (
            np.mean(np.sign(actual) == np.sign(predicted)) * 100
        )

    return mae, rmse, directional_accuracy


def load_predictions():
    """Load all prediction files and standardize their date columns."""

    loaded = {}

    for model_name, (relative_path, model_type) in FILES.items():

        path = ROOT / relative_path

        if not path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {path}\n"
                "Vérifie le chemin du fichier."
            )

        df = pd.read_csv(path)

        if model_type == "arima":
            required = {"Date", "Actual_Return", "Predicted_Return"}

            if not required.issubset(df.columns):
                raise ValueError(
                    f"Colonnes manquantes dans le fichier ARIMA : {path}"
                )

            df = df.rename(columns={
                "Date": "Target_Date",
                "Predicted_Return": model_name,
            })

            df["Target_Date"] = pd.to_datetime(df["Target_Date"])

            loaded[model_name] = df[
                ["Target_Date", "Actual_Return", model_name]
            ]

        elif model_type == "ml":
            df["Target_Date"] = pd.to_datetime(df["Target_Date"])

            loaded[model_name] = df[
                ["Target_Date", "Actual_Return", "Predicted_Return"]
            ].rename(columns={
                "Predicted_Return": model_name
            })

        else:
            df["Target_Date"] = pd.to_datetime(df["Target_Date"])

            baseline_columns = [
                "Zero_Return",
                "Historical_Mean",
                "Last_Return",
                "Rolling_Mean_5",
                "Rolling_Mean_20",
            ]

            loaded[model_name] = df[
                ["Target_Date", "Actual_Return"] + baseline_columns
            ]

    return loaded


def build_aligned_dataset(loaded):
    """Keep only target dates shared by every model."""

    # Use Random Forest as the reference date/actual-return series.
    reference = loaded["Random Forest"].copy()

    common = reference[
        ["Target_Date", "Actual_Return"]
    ].copy()

    # Merge every other model on Target_Date.
    for model_name, df in loaded.items():

        if model_name == "Random Forest":
            common = common.merge(
                df[["Target_Date", model_name]],
                on="Target_Date",
                how="inner",
            )

        elif model_name == "Baselines":
            common = common.merge(
                df,
                on="Target_Date",
                how="inner",
                suffixes=("", "_baseline"),
            )

        else:
            common = common.merge(
                df[["Target_Date", "Actual_Return", model_name]],
                on="Target_Date",
                how="inner",
                suffixes=("", f"_{model_name}"),
            )

            # Check that actual returns agree across files.
            actual_col = f"Actual_Return_{model_name}"

            if actual_col in common.columns:
                if not np.allclose(
                    common["Actual_Return"],
                    common[actual_col],
                    atol=1e-10,
                ):
                    raise ValueError(
                        f"Les rendements réels ne correspondent pas "
                        f"pour {model_name}."
                    )

                common = common.drop(columns=[actual_col])

    common = common.sort_values("Target_Date").reset_index(drop=True)

    return common


def evaluate_models(data):
    """Calculate comparable metrics on the common validation dates."""

    prediction_columns = {
        "ARIMA(0,0,1)": "ARIMA(0,0,1)",
        "Ridge": "Ridge",
        "Random Forest": "Random Forest",
        "MLP": "MLP",
        "Zero Return": "Zero_Return",
        "Historical Mean": "Historical_Mean",
        "Last Return": "Last_Return",
        "Rolling Mean 5": "Rolling_Mean_5",
        "Rolling Mean 20": "Rolling_Mean_20",
    }

    results = []

    actual = data["Actual_Return"]

    for model_name, prediction_column in prediction_columns.items():

        predicted = data[prediction_column]

        mae, rmse, da = calculate_metrics(actual, predicted)

        if model_name in [
            "ARIMA(0,0,1)",
            "Ridge",
            "Random Forest",
            "MLP",
        ]:
            family = (
                "Econometric"
                if model_name.startswith("ARIMA")
                else "Machine Learning"
            )
        else:
            family = "Baseline"

        results.append({
            "Model": model_name,
            "Family": family,
            "Observations": len(data),
            "MAE": mae,
            "RMSE": rmse,
            "Directional_Accuracy": da,
        })

    results_df = pd.DataFrame(results)

    return results_df.sort_values(
        "RMSE"
    ).reset_index(drop=True)


def main():

    print("=" * 70)
    print("GLOBAL MODEL COMPARISON | B02 - IWM")
    print("=" * 70)

    print("\n[1/4] Chargement des prédictions...")
    loaded = load_predictions()

    for model_name, df in loaded.items():
        print(f"[OK] {model_name}: {len(df)} observations")

    print("\n[2/4] Alignement des dates cibles...")
    aligned = build_aligned_dataset(loaded)

    print(f"[OK] Dates communes : {len(aligned)}")
    print(
        f"[OK] Première date : "
        f"{aligned['Target_Date'].min().date()}"
    )
    print(
        f"[OK] Dernière date : "
        f"{aligned['Target_Date'].max().date()}"
    )

    print("\n[3/4] Calcul des métriques...")
    comparison = evaluate_models(aligned)

    print("\n[4/4] Sauvegarde des résultats...")

    output_dir = ROOT / "results" / "ml"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = (
        output_dir / "global_model_comparison_validation.csv"
    )

    predictions_path = (
        output_dir / "global_validation_predictions_aligned.csv"
    )

    comparison.to_csv(comparison_path, index=False)
    aligned.to_csv(predictions_path, index=False)

    print("\n" + "=" * 70)
    print("RESULTATS - VALIDATION")
    print("=" * 70)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nFichiers générés :")
    print(f"[OK] {comparison_path.relative_to(ROOT)}")
    print(f"[OK] {predictions_path.relative_to(ROOT)}")

    print("\nNote : DA du Zero Return = NaN (non pertinente).")
    print("Le jeu Test n'a pas été utilisé.")
    print("\nComparaison globale terminée.")


if __name__ == "__main__":
    main()

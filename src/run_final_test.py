
import warnings
import numpy as np
import pandas as pd

from pathlib import Path

from models.baseline import generate_baseline
from models.arima import rolling_forecast, calculate_metrics
from models.sarima import rolling_forecast_sarima
from models.sarimax import rolling_forecast_sarimax


# ==================================================
# 1. CHEMINS
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"

RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Date"])
validation = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["Date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Date"])

for name, df in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    if df.empty:
        raise ValueError(f"Le jeu {name} est vide.")

    if df["Date"].isna().any():
        raise ValueError(f"Dates manquantes dans {name}.")

    if df["Date"].duplicated().any():
        raise ValueError(f"Dates dupliquees dans {name}.")

    if not df["Date"].is_monotonic_increasing:
        raise ValueError(f"Dates non chronologiques dans {name}.")

    if df["IWM_Return"].isna().any():
        raise ValueError(f"Rendements IWM manquants dans {name}.")

    if not np.isfinite(
        df["IWM_Return"].to_numpy(dtype=float)
    ).all():
        raise ValueError(f"Rendements IWM invalides dans {name}.")


# Vérifier la séparation temporelle

if train["Date"].max() >= validation["Date"].min():
    raise ValueError("Chevauchement entre Train et Validation.")

if validation["Date"].max() >= test["Date"].min():
    raise ValueError("Chevauchement entre Validation et Test.")


# ==================================================
# 3. HISTORIQUE DISPONIBLE AVANT LE TEST
# ==================================================

history = pd.concat(
    [train, validation],
    ignore_index=True
)

history_values = history["IWM_Return"].to_numpy(dtype=float)

test_values = test["IWM_Return"].to_numpy(dtype=float)

test_dates = test["Date"].reset_index(drop=True)

print("========================================")
print("EVALUATION FINALE SUR TEST")
print("========================================")

print("Historique initial :", len(history))
print("Observations Test :", len(test))
print("Premiere date Test :", test_dates.min().date())
print("Derniere date Test :", test_dates.max().date())


# ==================================================
# 4. MODELES DE REFERENCE
# ==================================================

print("\nCalcul des modeles de reference...")

baseline_forecasts = generate_baseline(
    history,
    test,
    "Test"
)

# Les prévisions sont produites chronologiquement.
# Les observations réelles ne sont ajoutées qu'après
# chaque prévision.


# ==================================================
# 5. ARIMA (0,0,1)
# ==================================================

print("\nCalcul ARIMA(0,0,1)...")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    arima_predictions = rolling_forecast(
        history_values,
        test_values,
        order=(0, 0, 1)
    )


# ==================================================
# 6. SARIMA (1,0,1) x (1,0,1,5)
# ==================================================

print("\nCalcul SARIMA...")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    sarima_predictions = rolling_forecast_sarima(
        history_values,
        test_values,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 5)
    )


# ==================================================
# 7. SARIMAX (1,0,1) x (1,0,1,5)
# ==================================================

print("\nCalcul SARIMAX...")

required_exog = ["SPY_Return_lag1"]

for name, df in [
    ("Historique", history),
    ("Test", test)
]:
    if df[required_exog].isna().any().any():
        raise ValueError(
            f"Variable exogene manquante dans {name}."
        )

    if not np.isfinite(
        df["SPY_Return_lag1"].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Variable exogene invalide dans {name}."
        )

history_exog = history[required_exog].to_numpy(dtype=float)

test_exog = test[required_exog].to_numpy(dtype=float)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    sarimax_predictions = rolling_forecast_sarimax(
        history_values,
        history_exog,
        test_values,
        test_exog,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 5)
    )


# ==================================================
# 8. VERIFICATION DES PREVISIONS
# ==================================================

predictions = {
    "Naive": baseline_forecasts["Naive_Forecast"].to_numpy(dtype=float),
    "Historical_Mean": baseline_forecasts[
        "Historical_Mean_Forecast"
    ].to_numpy(dtype=float),
    "Moving_Average_20": baseline_forecasts[
        "Moving_Average_Forecast"
    ].to_numpy(dtype=float),
    "ARIMA_0_0_1": arima_predictions,
    "SARIMA_1_0_1": sarima_predictions,
    "SARIMAX_1_0_1": sarimax_predictions
}

for model_name, forecast_values in predictions.items():

    if len(forecast_values) != len(test):
        raise ValueError(
            f"Nombre de prévisions incorrect pour {model_name}."
        )

    if not np.isfinite(forecast_values).all():
        raise ValueError(
            f"Prévisions invalides pour {model_name}."
        )


# ==================================================
# 9. FICHIER DES PREVISIONS
# ==================================================

forecast_df = pd.DataFrame({
    "Date": test_dates,
    "Actual_Return": test_values,
    "Naive_Forecast": predictions["Naive"],
    "Historical_Mean_Forecast": predictions["Historical_Mean"],
    "Moving_Average_20_Forecast": predictions["Moving_Average_20"],
    "ARIMA_0_0_1_Forecast": predictions["ARIMA_0_0_1"],
    "SARIMA_1_0_1_Forecast": predictions["SARIMA_1_0_1"],
    "SARIMAX_1_0_1_Forecast": predictions["SARIMAX_1_0_1"]
})

forecast_path = RESULTS_DIR / "final_test_forecasts.csv"

forecast_df.to_csv(forecast_path, index=False)


# ==================================================
# 10. COMPARAISON DES MODELES
# ==================================================

comparison_results = []

for model_name, forecast_values in predictions.items():

    metrics = calculate_metrics(
        test_values,
        forecast_values
    )

    comparison_results.append({
        "Model": model_name,
        "Observations": len(test),
        **metrics
    })

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    "RMSE"
).reset_index(drop=True)

comparison_df.insert(
    0,
    "Test_Rank",
    range(1, len(comparison_df) + 1)
)

comparison_path = RESULTS_DIR / "final_test_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)


# ==================================================
# 11. AFFICHAGE
# ==================================================

print("\n========================================")
print("COMPARAISON FINALE SUR TEST")
print("========================================")

print(comparison_df.to_string(index=False))

print("\n========================================")
print("FICHIERS GENERES")
print("========================================")

print(forecast_path)
print(comparison_path)

print("\nSUCCES : evaluation finale terminee.")
print("Les parametres ont ete conserves depuis Validation.")

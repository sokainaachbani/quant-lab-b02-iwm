import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA

from models.arima import rolling_forecast, calculate_metrics


# ==================================================
# 1. Définition des chemins
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"

RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Chargement des données
# ==================================================

train = pd.read_csv(DATA_DIR / "train.csv")

validation = pd.read_csv(DATA_DIR / "validation.csv")

train["Date"] = pd.to_datetime(train["Date"])
validation["Date"] = pd.to_datetime(validation["Date"])

train_values = train["IWM_Return"].to_numpy(dtype=float)

validation_values = validation["IWM_Return"].to_numpy(dtype=float)

print("Nombre de données train :", len(train_values))
print("Nombre de données validation :", len(validation_values))


# ==================================================
# 3. Configurations ARIMA à comparer
# ==================================================

orders = [
    (1, 0, 0),
    (0, 0, 1),
    (1, 0, 1),
    (2, 0, 1),
    (1, 0, 2)
]


# ==================================================
# 4. Entraînement et évaluation
# ==================================================

comparison_results = []

all_forecasts = []

for order in orders:

    print(f"\nEntraînement ARIMA{order}...")

    try:
        # Calcul de AIC et BIC sur l'échantillon d'apprentissage (Train uniquement)
        fitted_model = ARIMA(train_values, order=order).fit()
        aic_score = fitted_model.aic
        bic_score = fitted_model.bic

        predictions = rolling_forecast(
            train_values,
            validation_values,
            order=order
        )

        metrics = calculate_metrics(
            validation_values,
            predictions
        )

        comparison_results.append({
            "Model": f"ARIMA{order}",
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "AIC": round(aic_score, 2),
            "BIC": round(bic_score, 2),
            **metrics
        })

        all_forecasts.append(
            pd.DataFrame({
                "Date": validation["Date"],
                "Actual_Return": validation_values,
                "Predicted_Return": predictions,
                "Model": f"ARIMA{order}"
            })
        )

        print("AIC (Train) :", round(aic_score, 2))
        print("BIC (Train) :", round(bic_score, 2))
        print("MAE :", round(metrics["MAE"], 6))
        print("RMSE :", round(metrics["RMSE"], 6))
        print(
            "Directional Accuracy :",
            round(metrics["Directional_Accuracy"], 2),
            "%"
        )

    except Exception as error:

        print(f"Erreur pour ARIMA{order} :", error)


# ==================================================
# 5. Comparaison des modèles
# ==================================================

if not comparison_results:
    raise RuntimeError("Aucun modèle ARIMA n'a pu être entraîné.")

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values("RMSE")

comparison_path = RESULTS_DIR / "arima_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)


# ==================================================
# 6. Sélection du meilleur modèle
# ==================================================

best_model = comparison_df.iloc[0]

best_name = best_model["Model"]

best_forecasts = pd.concat(
    all_forecasts,
    ignore_index=True
)

best_forecasts = best_forecasts[
    best_forecasts["Model"] == best_name
].copy()

forecast_path = RESULTS_DIR / "arima_validation_forecasts.csv"

best_forecasts.to_csv(forecast_path, index=False)


# ==================================================
# 7. Affichage des résultats
# ==================================================

print("\n========================================")
print("COMPARAISON DES MODELES ARIMA")
print("========================================")

print(comparison_df.to_string(index=False))

print("\nMeilleur modèle :", best_name)

print("\nFichiers générés :")
print(comparison_path)
print(forecast_path)

import pandas as pd
from pathlib import Path

from models.sarima import rolling_forecast_sarima
from models.arima import calculate_metrics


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
# 3. Configurations SARIMA
# ==================================================

seasonal_orders = [
    (1, 0, 0, 5),
    (0, 0, 1, 5),
    (1, 0, 1, 5)
]


# ==================================================
# 4. Entraînement et évaluation
# ==================================================

comparison_results = []
all_forecasts = []

for seasonal_order in seasonal_orders:

    print(f"\nEntraînement SARIMA avec saisonnalité {seasonal_order}...")

    try:

        predictions = rolling_forecast_sarima(
            train_values,
            validation_values,
            order=(1, 0, 1),
            seasonal_order=seasonal_order
        )

        metrics = calculate_metrics(
            validation_values,
            predictions
        )

        model_name = f"SARIMA(1,0,1)x{seasonal_order}"

        comparison_results.append({
            "Model": model_name,
            "Seasonal_Order": str(seasonal_order),
            **metrics
        })

        all_forecasts.append(
            pd.DataFrame({
                "Date": validation["Date"],
                "Actual_Return": validation_values,
                "Predicted_Return": predictions,
                "Model": model_name
            })
        )

        print("MAE :", round(metrics["MAE"], 6))
        print("RMSE :", round(metrics["RMSE"], 6))
        print(
            "Directional Accuracy :",
            round(metrics["Directional_Accuracy"], 2),
            "%"
        )

    except Exception as error:

        print(f"Erreur SARIMA {seasonal_order} :", error)


# ==================================================
# 5. Comparaison des modèles
# ==================================================

if not comparison_results:
    raise RuntimeError("Aucun modèle SARIMA n'a pu être entraîné.")

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values("RMSE").reset_index(drop=True)

comparison_path = RESULTS_DIR / "sarima_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)


# ==================================================
# 6. Sélection du meilleur modèle
# ==================================================

best_model = comparison_df.iloc[0]

best_forecasts = pd.concat(
    all_forecasts,
    ignore_index=True
)

best_forecasts = best_forecasts[
    best_forecasts["Model"] == best_model["Model"]
].copy()

forecast_path = RESULTS_DIR / "sarima_validation_forecasts.csv"

best_forecasts.to_csv(forecast_path, index=False)


# ==================================================
# 7. Affichage des résultats
# ==================================================

print("\n========================================")
print("COMPARAISON DES MODELES SARIMA")
print("========================================")

print(comparison_df.to_string(index=False))

print("\nMeilleur modèle :", best_model["Model"])

print("\nFichiers générés :")
print(comparison_path)
print(forecast_path)

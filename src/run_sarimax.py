
import pandas as pd
from pathlib import Path

from models.sarimax import rolling_forecast_sarimax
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

train_exog = train[["SPY_Return_lag1"]].to_numpy(dtype=float)
validation_exog = validation[["SPY_Return_lag1"]].to_numpy(dtype=float)

print("Nombre de données train :", len(train_values))
print("Nombre de données validation :", len(validation_values))

print("Variable exogène utilisée : SPY_Return_lag1")


# ==================================================
# 3. Configurations SARIMAX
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

    print(f"\nEntraînement SARIMAX avec saisonnalité {seasonal_order}...")

    try:

        predictions = rolling_forecast_sarimax(
            train_values,
            train_exog,
            validation_values,
            validation_exog,
            order=(1, 0, 1),
            seasonal_order=seasonal_order
        )

        metrics = calculate_metrics(
            validation_values,
            predictions
        )

        model_name = f"SARIMAX(1,0,1)x{seasonal_order}"

        comparison_results.append({
            "Model": model_name,
            "Seasonal_Order": str(seasonal_order),
            "Exogenous_Variable": "SPY_Return_lag1",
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

        print(f"Erreur SARIMAX {seasonal_order} :", error)


# ==================================================
# 5. Comparaison des modèles
# ==================================================

if not comparison_results:
    raise RuntimeError("Aucun modèle SARIMAX n'a pu être entraîné.")

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    "RMSE"
).reset_index(drop=True)

comparison_path = RESULTS_DIR / "sarimax_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)


# ==================================================
# 6. Sélection du meilleur modèle
# ==================================================

all_forecasts_df = pd.concat(
    all_forecasts,
    ignore_index=True
)

best_forecasts = all_forecasts_df[
    all_forecasts_df["Model"] == comparison_df.iloc[0]["Model"]
].copy()

forecast_path = RESULTS_DIR / "sarimax_validation_forecasts.csv"

best_forecasts.to_csv(forecast_path, index=False)


# ==================================================
# 7. Affichage des résultats
# ==================================================

print("\n========================================")
print("COMPARAISON DES MODELES SARIMAX")
print("========================================")

print(comparison_df.to_string(index=False))

print("\nMeilleur modèle :", comparison_df.iloc[0]["Model"])

print("\nFichiers générés :")
print(comparison_path)
print(forecast_path)

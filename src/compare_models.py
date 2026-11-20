
import numpy as np
import pandas as pd
from pathlib import Path


# ==================================================
# 1. Définition des chemins
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"

OUTPUT_PATH = RESULTS_DIR / "global_model_comparison.csv"


# ==================================================
# 2. Fonction de calcul des métriques
# ==================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    directional_accuracy = (
        np.mean(np.sign(actual) == np.sign(predicted)) * 100
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }


# ==================================================
# 3. Chargement des résultats Baseline
# ==================================================

baseline = pd.read_csv(
    RESULTS_DIR / "baseline_validation.csv"
)

actual = baseline["Actual_Return"].to_numpy(dtype=float)

comparison_results = []

baseline_models = {
    "Naive": "Naive_Forecast"
}

for model_name, column_name in baseline_models.items():

    predictions = baseline[column_name].to_numpy(dtype=float)

    metrics = calculate_metrics(actual, predictions)

    comparison_results.append({
        "Model": model_name,
        "Family": "Baseline",
        **metrics
    })


# ==================================================
# 4. Chargement du meilleur ARIMA
# ==================================================

arima = pd.read_csv(
    RESULTS_DIR / "arima_comparison.csv"
)

best_arima = arima.sort_values("RMSE").iloc[0]

comparison_results.append({
    "Model": best_arima["Model"],
    "Family": "ARIMA",
    "MAE": best_arima["MAE"],
    "RMSE": best_arima["RMSE"],
    "Directional_Accuracy": best_arima["Directional_Accuracy"]
})


# ==================================================
# 5. Chargement du meilleur SARIMA
# ==================================================

sarima = pd.read_csv(
    RESULTS_DIR / "sarima_comparison.csv"
)

best_sarima = sarima.sort_values("RMSE").iloc[0]

comparison_results.append({
    "Model": best_sarima["Model"],
    "Family": "SARIMA",
    "MAE": best_sarima["MAE"],
    "RMSE": best_sarima["RMSE"],
    "Directional_Accuracy": best_sarima["Directional_Accuracy"]
})


# ==================================================
# 6. Chargement du meilleur SARIMAX
# ==================================================

sarimax = pd.read_csv(
    RESULTS_DIR / "sarimax_comparison.csv"
)

best_sarimax = sarimax.sort_values("RMSE").iloc[0]

comparison_results.append({
    "Model": best_sarimax["Model"],
    "Family": "SARIMAX",
    "MAE": best_sarimax["MAE"],
    "RMSE": best_sarimax["RMSE"],
    "Directional_Accuracy": best_sarimax["Directional_Accuracy"]
})


# ==================================================
# 7. Comparaison globale
# ==================================================

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    "RMSE"
).reset_index(drop=True)

comparison_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==================================================
# 8. Affichage des résultats
# ==================================================

print("\n==============================================")
print("COMPARAISON GLOBALE DES MODELES - VALIDATION")
print("==============================================")

print(comparison_df.to_string(index=False))

print("\nMeilleur modèle selon le RMSE :")
print(comparison_df.iloc[0]["Model"])

print("\nFichier généré :")
print(OUTPUT_PATH)

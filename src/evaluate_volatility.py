
import numpy as np
import pandas as pd
from pathlib import Path


# ==================================================
# 1. Charger les prévisions ARIMA-GARCH
# ==================================================

df = pd.read_csv(
    "reports/risk/volatility_validation.csv"
)


# ==================================================
# 2. Vérifier les données nécessaires
# ==================================================

required_columns = [
    "Actual_Return",
    "ARIMA_Forecast",
    "Actual_Residual",
    "GARCH_Volatility_Forecast_Decimal"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Colonnes nécessaires manquantes.")

if not np.isfinite(
    df[required_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Valeurs manquantes ou invalides.")

if (df["GARCH_Volatility_Forecast_Decimal"] <= 0).any():
    raise ValueError("Les volatilités prévues doivent être positives.")


# ==================================================
# 3. Construire les mesures de comparaison
# ==================================================

# Proxy de volatilité observée :
# valeur absolue du résidu ARIMA
realized_volatility_proxy = np.abs(
    df["Actual_Residual"].to_numpy(dtype=float)
)

# Variance proxy observée
realized_variance_proxy = realized_volatility_proxy ** 2

# Volatilité prévue par GARCH en rendement décimal
forecast_volatility = df[
    "GARCH_Volatility_Forecast_Decimal"
].to_numpy(dtype=float)

# Variance prévue par GARCH
forecast_variance = forecast_volatility ** 2


# ==================================================
# 4. Calculer les indicateurs d'évaluation
# ==================================================

# MAE
mae_volatility = np.mean(
    np.abs(
        forecast_volatility - realized_volatility_proxy
    )
)

# RMSE
rmse_volatility = np.sqrt(
    np.mean(
        (
            forecast_volatility - realized_volatility_proxy
        ) ** 2
    )
)

# QLIKE
epsilon = 1e-12

qlike = np.mean(
    np.log(forecast_variance + epsilon)
    + realized_variance_proxy
    / (forecast_variance + epsilon)
)

# Corrélation entre volatilité prévue et proxy observé
correlation = np.corrcoef(
    forecast_volatility,
    realized_volatility_proxy
)[0, 1]


# ==================================================
# 5. Enregistrer les résultats
# ==================================================

results = pd.DataFrame([{
    "Mean_Model": "ARIMA(0,0,1)",
    "Volatility_Model": "GARCH(1,1)",
    "Observations": len(df),
    "MAE_Volatility_Proxy": mae_volatility,
    "RMSE_Volatility_Proxy": rmse_volatility,
    "QLIKE": qlike,
    "Correlation_Volatility_Proxy": correlation
}])

output_path = Path(
    "reports/risk/volatility_validation_metrics.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(output_path, index=False)


# ==================================================
# 6. Affichage
# ==================================================

print("\n==========================================")
print("EVALUATION VOLATILITE ARIMA-GARCH")
print("==========================================")

print(results.to_string(index=False))

print("\nFichier enregistré :", output_path)

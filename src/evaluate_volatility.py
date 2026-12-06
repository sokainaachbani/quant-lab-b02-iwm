
import numpy as np
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RISK_DIR = ROOT_DIR / "reports" / "risk"


# 1. Charger les prévisions de validation
df = pd.read_csv(RISK_DIR / "volatility_validation.csv")

# 2. Vérifier les données
required_columns = [
    "Actual_Residual",
    "GARCH_Volatility_Forecast_Decimal"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Colonnes nécessaires manquantes.")

if not np.isfinite(
    df[required_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Valeurs manquantes ou invalides.")

# 3. Construire les mesures de comparaison
# Carré du résidu observé : proxy de variance réalisée
realized_variance_proxy = (
    df["Actual_Residual"].to_numpy(dtype=float) ** 2
)

# Variance prévue par GARCH en rendement décimal au carré
forecast_volatility = df[
    "GARCH_Volatility_Forecast_Decimal"
].to_numpy(dtype=float)

forecast_variance = forecast_volatility ** 2

# 4. Calculer les indicateurs
mae_volatility = np.mean(
    np.abs(
        forecast_volatility
        - np.sqrt(realized_variance_proxy)
    )
)

rmse_volatility = np.sqrt(
    np.mean(
        (
            forecast_volatility
            - np.sqrt(realized_variance_proxy)
        ) ** 2
    )
)

# QLIKE : évaluation de la prévision de variance
epsilon = 1e-12

qlike = np.mean(
    np.log(forecast_variance + epsilon)
    + realized_variance_proxy
    / (forecast_variance + epsilon)
)

correlation = np.corrcoef(
    forecast_volatility,
    np.sqrt(realized_variance_proxy)
)[0, 1]

# 5. Enregistrer les résultats
results = pd.DataFrame([{
    "Observations": len(df),
    "MAE_Volatility_Proxy": mae_volatility,
    "RMSE_Volatility_Proxy": rmse_volatility,
    "QLIKE": qlike,
    "Correlation_Volatility_Proxy": correlation
}])

RISK_DIR.mkdir(parents=True, exist_ok=True)
output_path = RISK_DIR / "volatility_validation_metrics.csv"

results.to_csv(output_path, index=False)

print("\n=== EVALUATION VOLATILITE - VALIDATION ===")
print(results.to_string(index=False))
print("\nFichier enregistré :", output_path)

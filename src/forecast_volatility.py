
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.sarima import fit_sarima
from src.models.garch import fit_garch


# ==================================================
# 1. Chargement des données
# ==================================================

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RISK_DIR = ROOT_DIR / "reports" / "risk"

train = pd.read_csv(DATA_DIR / "train.csv")

validation = pd.read_csv(DATA_DIR / "validation.csv")

train_returns = train["IWM_Return"].to_numpy(dtype=float)
validation_returns = validation["IWM_Return"].to_numpy(dtype=float)


# ==================================================
# 2. Estimation SARIMA sur TRAIN
# ==================================================

sarima_model = fit_sarima(
    train_returns,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

train_residuals = np.asarray(
    sarima_model.resid,
    dtype=float
)


# ==================================================
# 3. Estimation GARCH(1,1) sur TRAIN
# ==================================================

garch_model = fit_garch(
    train_residuals,
    p=1,
    q=1,
    distribution="t"
)

# Paramètres estimés et conservés pendant la validation
omega = float(garch_model.params["omega"])
alpha = float(garch_model.params["alpha[1]"])
beta = float(garch_model.params["beta[1]"])

# Dernier résidu et dernière variance conditionnelle du train
previous_residual = train_residuals[-1] * 100

previous_variance = float(
    garch_model.conditional_volatility[-1] ** 2
)


# ==================================================
# 4. Prévisions récursives sur VALIDATION
# ==================================================

sarima_state = sarima_model

forecasts = []

for i, actual_return in enumerate(validation_returns):

    # A. Prévision du rendement par SARIMA
    mean_forecast = float(
        np.asarray(
            sarima_state.forecast(steps=1)
        ).reshape(-1)[0]
    )

    # B. Prévision de variance GARCH
    # Utilisation uniquement des informations disponibles
    # jusqu'à la veille.
    variance_forecast = (
        omega
        + alpha * previous_residual ** 2
        + beta * previous_variance
    )

    volatility_percent = np.sqrt(variance_forecast)
    volatility_decimal = volatility_percent / 100

    # C. Observation réelle et calcul du résidu du jour
    actual_residual = actual_return - mean_forecast

    forecasts.append({
        "Date": validation.loc[i, "Date"],
        "Actual_Return": actual_return,
        "SARIMA_Forecast": mean_forecast,
        "Actual_Residual": actual_residual,
        "GARCH_Variance_Forecast_Percent2": variance_forecast,
        "GARCH_Volatility_Forecast_Percent": volatility_percent,
        "GARCH_Volatility_Forecast_Decimal": volatility_decimal
    })

    # D. Mise à jour après observation réelle
    # Ces informations serviront uniquement au jour suivant.
    previous_residual = actual_residual * 100
    previous_variance = variance_forecast

    sarima_state = sarima_state.append(
        [actual_return],
        refit=False
    )


# ==================================================
# 5. Enregistrement des résultats
# ==================================================

results = pd.DataFrame(forecasts)

output_dir = RISK_DIR
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "volatility_validation.csv"

results.to_csv(
    output_path,
    index=False
)


# ==================================================
# 6. Affichage
# ==================================================

print("\n==========================================")
print("PREVISIONS GARCH - VALIDATION")
print("==========================================")

print("\nNombre de prévisions :", len(results))

print("\nPremières observations :")
print(results.head().to_string(index=False))

print("\nStatistiques de volatilité prévue :")
print(
    results["GARCH_Volatility_Forecast_Decimal"]
    .describe()
)

print("\nFichier enregistré :", output_path)

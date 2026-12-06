
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.sarima import fit_sarima
from src.models.garch import fit_garch

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RISK_DIR = ROOT_DIR / "reports" / "risk"


# ==========================================
# 1. Charger les données d'entraînement
# ==========================================

train = pd.read_csv(DATA_DIR / "train.csv")

returns = train["IWM_Return"].to_numpy(dtype=float)


# ==========================================
# 2. Estimer SARIMA et GARCH sur train
# ==========================================

sarima_model = fit_sarima(
    returns,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

residuals = np.asarray(sarima_model.resid, dtype=float)

garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)

# Degrés de liberté de Student-t
nu = float(garch_model.params["nu"])

print(f"Degrés de liberté Student-t : {nu:.4f}")


# ==========================================
# 3. Charger les prévisions de validation
# ==========================================

df = pd.read_csv(RISK_DIR / "volatility_validation.csv")

required_columns = [
    "Date",
    "SARIMA_Forecast",
    "GARCH_Volatility_Forecast_Decimal"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Colonnes nécessaires manquantes.")

if df[required_columns].isna().any().any():
    raise ValueError("Valeurs manquantes dans les prévisions.")


# ==========================================
# 4. Préparer les paramètres
# ==========================================

mean_forecast = df["SARIMA_Forecast"].to_numpy(dtype=float)

sigma = df[
    "GARCH_Volatility_Forecast_Decimal"
].to_numpy(dtype=float)

# Student-t standardisée pour avoir une variance égale à 1
scale = np.sqrt((nu - 2) / nu)


# ==========================================
# 5. Calculer VaR et ES
# ==========================================

for confidence in [0.95, 0.99]:

    alpha = 1 - confidence

    # Quantile inférieur de Student-t
    quantile_raw = t.ppf(alpha, df=nu)

    quantile_standardized = scale * quantile_raw

    # Quantile conditionnel moyen dans la queue gauche
    density_raw = t.pdf(quantile_raw, df=nu)

    expected_tail_raw = (
        -((nu + quantile_raw**2) / (nu - 1))
        * density_raw
        / alpha
    )

    expected_tail_standardized = (
        scale * expected_tail_raw
    )

    # Quantile du rendement prévu
    return_quantile = (
        mean_forecast
        + sigma * quantile_standardized
    )

    # Rendement moyen dans la queue gauche
    expected_tail_return = (
        mean_forecast
        + sigma * expected_tail_standardized
    )

    # VaR et ES exprimées comme pertes positives
    var_loss = -return_quantile
    es_loss = -expected_tail_return

    # Pour un portefeuille de 100 000 USD
    portfolio_value = 100_000

    df[f"VaR_{int(confidence * 100)}_Return"] = var_loss
    df[f"ES_{int(confidence * 100)}_Return"] = es_loss

    df[f"VaR_{int(confidence * 100)}_USD"] = (
        var_loss * portfolio_value
    )

    df[f"ES_{int(confidence * 100)}_USD"] = (
        es_loss * portfolio_value
    )


# ==========================================
# 6. Enregistrer les résultats
# ==========================================

RISK_DIR.mkdir(parents=True, exist_ok=True)
output_path = RISK_DIR / "var_es_validation.csv"

df.to_csv(output_path, index=False)

print("\n=== VaR ET ES - VALIDATION ===")

print(
    df[
        [
            "Date",
            "VaR_95_Return",
            "ES_95_Return",
            "VaR_95_USD",
            "ES_95_USD",
            "VaR_99_USD",
            "ES_99_USD"
        ]
    ].head()
)

print(f"\nFichier enregistré : {output_path}")

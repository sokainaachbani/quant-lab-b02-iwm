
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import t

from src.models.arima import fit_arima
from src.models.garch import fit_garch


# ==========================================
# 1. Charger les données d'entraînement
# ==========================================

train = pd.read_csv(
    "data/processed/econometric_splits/train.csv"
)

returns = train["IWM_Return"].to_numpy(dtype=float)


# ==========================================
# 2. Estimer ARIMA et GARCH sur TRAIN
# ==========================================

arima_model = fit_arima(
    returns,
    order=(0, 0, 1)
)

residuals = np.asarray(
    arima_model.resid,
    dtype=float
)

garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)

# Degrés de liberté de Student-t
nu = float(garch_model.params["nu"])

if nu <= 2:
    raise ValueError(
        "Les degrés de liberté doivent être supérieurs à 2."
    )

print(f"Degrés de liberté Student-t : {nu:.4f}")


# ==========================================
# 3. Charger les prévisions de validation
# ==========================================

df = pd.read_csv(
    "reports/risk/volatility_validation.csv"
)

required_columns = [
    "Date",
    "ARIMA_Forecast",
    "GARCH_Volatility_Forecast_Decimal"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Colonnes nécessaires manquantes.")

if not np.isfinite(
    df[required_columns[["Date"] if False else 1:]].to_numpy(dtype=float)
).all():
    raise ValueError("Valeurs numériques manquantes ou invalides.")


# ==========================================
# 4. Préparer les paramètres
# ==========================================

mean_forecast = df[
    "ARIMA_Forecast"
].to_numpy(dtype=float)

sigma = df[
    "GARCH_Volatility_Forecast_Decimal"
].to_numpy(dtype=float)

if (sigma <= 0).any():
    raise ValueError("Les volatilités doivent être positives.")

# Student-t standardisée pour avoir une variance égale à 1
scale = np.sqrt((nu - 2) / nu)


# ==========================================
# 5. Calculer VaR et ES
# ==========================================

portfolio_value = 100_000

for confidence in [0.95, 0.99]:

    alpha = 1 - confidence

    # Quantile inférieur de Student-t
    quantile_raw = t.ppf(alpha, df=nu)

    quantile_standardized = scale * quantile_raw

    # Espérance conditionnelle dans la queue gauche
    density_raw = t.pdf(quantile_raw, df=nu)

    expected_tail_raw = (
        -((nu + quantile_raw**2) / (nu - 1))
        * density_raw
        / alpha
    )

    expected_tail_standardized = (
        scale * expected_tail_raw
    )

    # Quantile conditionnel du rendement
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

output_path = Path(
    "reports/risk/var_es_validation.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)


# ==========================================
# 7. Afficher les résultats
# ==========================================

print("\n====================================")
print("VaR ET ES - ARIMA-GARCH(1,1)")
print("====================================")

print("\nPremières observations :")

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
    ].head().to_string(index=False)
)

print(f"\nNombre d'observations : {len(df)}")
print(f"Valeur du portefeuille : {portfolio_value} USD")
print(f"\nFichier enregistré : {output_path}")

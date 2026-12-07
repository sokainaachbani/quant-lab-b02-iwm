
import pandas as pd

from src.models.arima import fit_arima
from src.models.sarima import fit_sarima
from src.models.sarimax import fit_sarimax

from src.risk import test_arch_effects, save_arch_comparison


# 1. Charger les données d'entraînement
df = pd.read_csv(
    "data/processed/econometric_splits/train.csv"
)

y = df["IWM_Return"].to_numpy(dtype=float)
x = df[["SPY_Return_lag1"]].to_numpy(dtype=float)


# 2. Estimer ARIMA(0,0,1)
arima_model = fit_arima(
    y,
    order=(0, 0, 1)
)

arima_result = test_arch_effects(
    arima_model.resid,
    lags=10
)


# 3. Estimer SARIMA
sarima_model = fit_sarima(
    y,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

sarima_result = test_arch_effects(
    sarima_model.resid,
    lags=10
)


# 4. Estimer SARIMAX
sarimax_model = fit_sarimax(
    y,
    x,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

sarimax_result = test_arch_effects(
    sarimax_model.resid,
    lags=10
)


# 5. Enregistrer la comparaison
comparison = save_arch_comparison(
    arima_result,
    sarima_result,
    sarimax_result,
    "reports/risk/arch_lm_comparison.csv"
)


# 6. Afficher les résultats
print("\n=== COMPARAISON ARCH-LM ===")
print(comparison.to_string(index=False))

print("\nFichier enregistré : reports/risk/arch_lm_comparison.csv")

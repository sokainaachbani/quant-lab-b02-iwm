
import pandas as pd

from src.models.arima import fit_arima
from src.models.garch import fit_garch


# 1. Charger les données d'entraînement
df = pd.read_csv(
    "data/processed/econometric_splits/train.csv"
)

returns = df["IWM_Return"].to_numpy(dtype=float)


# 2. Estimer ARIMA(0,0,1)
arima_model = fit_arima(
    returns,
    order=(0, 0, 1)
)


# 3. Extraire les résidus ARIMA
residuals = arima_model.resid


# 4. Estimer GARCH(1,1) sur les résidus ARIMA
garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)


# 5. Afficher les résultats
print("\n====================================")
print("ESTIMATION DU MODELE ARIMA-GARCH(1,1)")
print("====================================")

print(garch_model.summary())

print("\nNombre d'observations :", garch_model.nobs)
print("Modèle de moyenne : ARIMA(0,0,1)")
print("Modèle de volatilité : GARCH(1,1)")
print("Distribution :", garch_model.model.distribution.name)

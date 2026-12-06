
import sys
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.sarima import fit_sarima
from src.models.garch import fit_garch

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"


# 1. Charger les données d'entraînement
df = pd.read_csv(DATA_DIR / "train.csv")

returns = df["IWM_Return"].to_numpy(dtype=float)

# 2. Estimer SARIMA
sarima_model = fit_sarima(
    returns,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

# 3. Extraire les résidus SARIMA
residuals = sarima_model.resid

# 4. Estimer GARCH(1,1)
garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)

# 5. Afficher les résultats
print("\n====================================")
print("ESTIMATION DU MODELE GARCH(1,1)")
print("====================================")

print(garch_model.summary())

print("\nNombre d'observations :", garch_model.nobs)
print("Distribution :", garch_model.model.distribution.name)

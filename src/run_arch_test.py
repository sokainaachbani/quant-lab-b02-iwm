
import sys
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.sarima import fit_sarima
from src.models.sarimax import fit_sarimax
from src.risk import test_arch_effects, save_arch_comparison

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RISK_DIR = ROOT_DIR / "reports" / "risk"
RISK_DIR.mkdir(parents=True, exist_ok=True)


# 1. Charger les données d'entraînement
df = pd.read_csv(DATA_DIR / "train.csv")

y = df["IWM_Return"].to_numpy(dtype=float)
x = df[["SPY_Return_lag1"]].to_numpy(dtype=float)

# 2. Estimer le modèle SARIMA
sarima_model = fit_sarima(
    y,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

sarima_result = test_arch_effects(
    sarima_model.resid,
    lags=10
)

# 3. Estimer le modèle SARIMAX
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

# 4. Enregistrer la comparaison
output_path = RISK_DIR / "arch_lm_comparison.csv"
comparison = save_arch_comparison(
    sarima_result,
    sarimax_result,
    output_path
)

# 5. Afficher les résultats
print("\n=== COMPARAISON ARCH-LM ===")
print(comparison.to_string(index=False))

print(f"\nFichier enregistré : {output_path}")

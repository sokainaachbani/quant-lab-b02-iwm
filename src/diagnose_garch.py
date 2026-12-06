
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.sarima import fit_sarima
from src.models.garch import fit_garch

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RISK_DIR = ROOT_DIR / "reports" / "risk"


# 1. Charger les données train
df = pd.read_csv(DATA_DIR / "train.csv")

returns = df["IWM_Return"].to_numpy(dtype=float)

# 2. Estimer SARIMA
sarima_model = fit_sarima(
    returns,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
)

# 3. Récupérer les résidus SARIMA
residuals = sarima_model.resid

# 4. Estimer GARCH(1,1)
garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)

# 5. Récupérer les résidus standardisés
std_residuals = pd.Series(
    garch_model.std_resid
).dropna()

# 6. Tests statistiques
lb = acorr_ljungbox(
    std_residuals,
    lags=[10],
    return_df=True
)

lb_squared = acorr_ljungbox(
    std_residuals ** 2,
    lags=[10],
    return_df=True
)

arch_stat, arch_pvalue, f_stat, f_pvalue = het_arch(
    std_residuals,
    nlags=10
)

jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
    std_residuals
)

# 7. Enregistrer les résultats
results = pd.DataFrame([{
    "Observations": len(std_residuals),
    "Ljung_Box_Statistic": lb["lb_stat"].iloc[0],
    "Ljung_Box_p_value": lb["lb_pvalue"].iloc[0],
    "Ljung_Box_Squared_Statistic": lb_squared["lb_stat"].iloc[0],
    "Ljung_Box_Squared_p_value": lb_squared["lb_pvalue"].iloc[0],
    "ARCH_LM_Statistic": arch_stat,
    "ARCH_LM_p_value": arch_pvalue,
    "Jarque_Bera_Statistic": jb_stat,
    "Jarque_Bera_p_value": jb_pvalue
}])

output_dir = RISK_DIR
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "garch_diagnostics.csv"
results.to_csv(output_path, index=False)

print("\n=== DIAGNOSTICS GARCH(1,1) ===")
print(results.to_string(index=False))
print("\nFichier enregistré :", output_path)

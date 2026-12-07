
import pandas as pd
import numpy as np

from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera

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


# 3. Récupérer les résidus ARIMA
residuals = arima_model.resid


# 4. Estimer GARCH(1,1) sur les résidus ARIMA
garch_model = fit_garch(
    residuals,
    p=1,
    q=1,
    distribution="t"
)


# 5. Récupérer les résidus standardisés
std_residuals = pd.Series(
    garch_model.std_resid
).replace([np.inf, -np.inf], np.nan).dropna()


# 6. Effectuer les tests statistiques

# Test de Ljung-Box sur les résidus standardisés
lb = acorr_ljungbox(
    std_residuals,
    lags=[10],
    return_df=True
)

# Test de Ljung-Box sur les résidus standardisés au carré
lb_squared = acorr_ljungbox(
    std_residuals ** 2,
    lags=[10],
    return_df=True
)

# Test ARCH-LM sur les résidus standardisés
arch_stat, arch_pvalue, f_stat, f_pvalue = het_arch(
    std_residuals,
    nlags=10
)

# Test de Jarque-Bera
jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
    std_residuals
)


# 7. Enregistrer les résultats
results = pd.DataFrame([{
    "Mean_Model": "ARIMA(0,0,1)",
    "Volatility_Model": "GARCH(1,1)",
    "Observations": len(std_residuals),
    "Ljung_Box_Statistic": lb["lb_stat"].iloc[0],
    "Ljung_Box_p_value": lb["lb_pvalue"].iloc[0],
    "Ljung_Box_Squared_Statistic": lb_squared["lb_stat"].iloc[0],
    "Ljung_Box_Squared_p_value": lb_squared["lb_pvalue"].iloc[0],
    "ARCH_LM_Statistic": arch_stat,
    "ARCH_LM_p_value": arch_pvalue,
    "Jarque_Bera_Statistic": jb_stat,
    "Jarque_Bera_p_value": jb_pvalue,
    "Skewness": skewness,
    "Kurtosis": kurtosis
}])


output_dir = Path("reports/risk")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "garch_diagnostics.csv"
results.to_csv(output_path, index=False)


# 8. Afficher les résultats
print("\n====================================")
print("DIAGNOSTICS DU MODELE ARIMA-GARCH(1,1)")
print("====================================")
print(results.to_string(index=False))

print("\nFichier enregistré :", output_path)

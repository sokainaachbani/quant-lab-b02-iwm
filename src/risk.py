
import numpy as np
import pandas as pd

from scipy.stats import chi2
from statsmodels.stats.diagnostic import het_arch


def test_arch_effects(residuals, lags=10):
    """
    Effectue le test ARCH-LM sur les résidus.

    H0 : absence d'effets ARCH.
    H1 : présence d'effets ARCH.
    """

    residuals = pd.Series(residuals).dropna()

    arch_stat, arch_pvalue, f_stat, f_pvalue = het_arch(
        residuals,
        nlags=lags
    )

    result = {
        "ARCH_LM_Statistic": arch_stat,
        "ARCH_LM_p_value": arch_pvalue,
        "F_Statistic": f_stat,
        "F_p_value": f_pvalue,
        "Lags": lags,
        "Conclusion": (
            "Effets ARCH détectés"
            if arch_pvalue < 0.05
            else "Aucun effet ARCH significatif détecté"
        )
    }

    return result


def save_arch_comparison(
    arima_result,
    sarima_result,
    sarimax_result,
    output_path
):
    """
    Enregistre la comparaison ARCH-LM des trois modèles.
    """

    comparison = pd.DataFrame([
        {"Model": "ARIMA(0,0,1)", **arima_result},
        {"Model": "SARIMA", **sarima_result},
        {"Model": "SARIMAX", **sarimax_result}
    ])

    comparison.to_csv(output_path, index=False)

    return comparison


def kupiec_pof_test(breaches, confidence_level):
    """
    Effectue le test de proportion des échecs de Kupiec (POF, 1995)
    pour le backtesting de la Value at Risk (VaR).

    H0 : le taux réel de dépassement est égal au taux théorique p = 1 - confidence_level.
    H1 : le taux réel diffère significativement du taux théorique.
    """

    breaches_arr = np.asarray(breaches, dtype=bool)
    n = int(len(breaches_arr))
    if n == 0:
        raise ValueError("La série de dépassements est vide.")

    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level doit être compris entre 0 et 1.")

    x = int(breaches_arr.sum())
    p_expected = 1.0 - float(confidence_level)
    p_observed = x / n

    # Log-vraisemblance sous H0 (taux théorique)
    ll_null = (n - x) * np.log(1.0 - p_expected) + x * np.log(p_expected)

    # Log-vraisemblance sous H1 (taux observé, avec gestion de x=0 ou x=n)
    ll_alt = 0.0
    if n - x > 0:
        ll_alt += (n - x) * np.log(1.0 - p_observed)
    if x > 0:
        ll_alt += x * np.log(p_observed)

    lr_stat = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    p_value = float(chi2.sf(lr_stat, df=1))

    return {
        "Observations": n,
        "Actual_Breaches": x,
        "Expected_Breach_Rate": p_expected,
        "Actual_Breach_Rate": p_observed,
        "Kupiec_LR_Statistic": lr_stat,
        "Kupiec_p_value": p_value,
        "Kupiec_Decision": (
            "PASS (couverture valide, H0 non rejetée)"
            if p_value >= 0.05
            else "FAIL (couverture rejetée à 5 %)"
        )
    }



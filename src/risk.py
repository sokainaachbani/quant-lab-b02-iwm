
import numpy as np
import pandas as pd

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


def save_arch_comparison(sarima_result, sarimax_result, output_path):
    """
    Enregistre la comparaison ARCH-LM de SARIMA et SARIMAX.
    """

    comparison = pd.DataFrame([
        {"Model": "SARIMA", **sarima_result},
        {"Model": "SARIMAX", **sarimax_result}
    ])

    comparison.to_csv(output_path, index=False)

    return comparison


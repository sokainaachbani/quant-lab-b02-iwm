"""Module de gestion du risque (D04 diagnostics ARCH/Kupiec + moteur journalier B02 D07)."""

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln, xlogy
from scipy.stats import chi2, t
from statsmodels.stats.diagnostic import het_arch

from src.features import get_feature_columns

# Même estimation sur Train que forecast_volatility_ml et calculate_var_es_ml.
PARAMS = "reports/risk_ml/parametres_train.csv"
VOLS = "reports/risk_ml/volatilite_validation.csv"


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




def reglage(table):
    requis = {"Modele", "Risque", "Omega_pct2", "Alpha", "Beta", "Nu"}
    if not requis.issubset(table.columns):
        raise ValueError("Colonnes manquantes dans le fichier des paramètres de Train.")
    p = table[(table.Modele == "random_forest") & (table.Risque == "GARCH(1,1)")]
    if len(p) != 1:
        raise ValueError("Paramètres GARCH de la forêt absents ou ambigus.")
    r = p.iloc[0]
    par = (float(r.Omega_pct2) / 1e4, float(r.Alpha), float(r.Beta), float(r.Nu))
    w, a, b, nu = par
    if not np.isfinite(par).all() or min(a, b) < 0 or a + b >= 1 or w <= 0 or nu <= 2:
        raise ValueError("Paramètres GARCH invalides.")
    return par


def suite(par, erreurs, h0):
    w, a, b, _ = par
    if not np.isfinite(erreurs).all() or h0 <= 0 or not np.isfinite(h0):
        raise ValueError("Initialisation de variance invalide.")
    if len(erreurs) == 0:
        return np.array([h0])
    return np.r_[h0, lfilter([1.0], [1.0, -b], w + a * np.asarray(erreurs) ** 2, zi=[b * h0])[0]]


def seuils(mu, sigma, nu, niveau):
    p = 1 - niveau / 100
    x = t.ppf(p, nu)
    s = sigma * np.sqrt((nu - 2) / nu)
    return -mu - s * x, -mu + s * (nu + x * x) * t.pdf(x, nu) / ((nu - 1) * p)


def couverture(pertes, var, es, niveau):
    p = 1 - niveau / 100
    masque = np.asarray(pertes) > np.asarray(var)
    n = len(masque)
    k = int(masque.sum())
    f = k / n
    lr = 2 * (xlogy(k, f / p) + xlogy(n - k, (1 - f) / (1 - p)))
    return {
        "Niveau (%)": niveau,
        "Séances": n,
        "Dépassements": k,
        "Attendus": n * p,
        "Taux (%)": 100 * f,
        "Kupiec p": chi2.sf(max(lr, 0), 1),
        "Perte si dépassement (%)": 100 * np.mean(np.asarray(pertes)[masque]) if k else np.nan,
        "ES prévue ces jours (%)": 100 * np.mean(np.asarray(es)[masque]) if k else np.nan,
    }


def construire_rf(train, params, blocs=False):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import TimeSeriesSplit

    x = train[get_feature_columns()].to_numpy(float)
    y = train.Target.to_numpy(float)
    if (
        len(x) != 1237
        or not train.Date.is_monotonic_increasing
        or not train.Date.is_unique
        or not train.Target_Date.dt.year.between(2018, 2022).all()
        or not (train.Date < train.Target_Date).all()
        or not np.array_equal(train.Date.to_numpy()[1:], train.Target_Date.to_numpy()[:-1])
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Calendrier Train du D05 invalide.")

    def foret():
        return RandomForestRegressor(**params, n_jobs=1)

    if not blocs:
        return foret().fit(x, y)
    return np.concatenate(
        [
            y[val] - foret().fit(x[tr], y[tr]).predict(x[val])
            for tr, val in TimeSeriesSplit(n_splits=5).split(x)
        ]
    )


def ajuster_garch(erreurs):
    # Student standardisée, variance initiale fixée sur Train.
    e = np.asarray(erreurs) * 100
    z = e**2
    initial = np.mean(z)
    if len(e) < 100 or not np.isfinite(z).all() or initial <= 0:
        raise ValueError("Résidus insuffisants.")

    def perte(x):
        w, a, b, v = x
        h = suite(x, e[:-1], initial)
        c = gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * np.log(np.pi * (v - 2))
        return np.mean(0.5 * np.log(h) - c + 0.5 * (v + 1) * np.log1p(z / ((v - 2) * h)))

    opt = minimize(
        perte,
        [initial * 0.03, 0.11, 0.86, 9.0],
        method="SLSQP",
        bounds=[(1e-8, None), (0, 0.999), (0, 0.999), (2.05, 200)],
        constraints={"type": "ineq", "fun": lambda x: 0.99999 - x[1] - x[2]},
        options={"ftol": 1e-12, "maxiter": 350},
    )
    if not opt.success:
        raise ValueError("Estimation GARCH sans convergence.")
    w, a, b, v = opt.x
    return (w / 1e4, a, b, v), suite((w, a, b, v), e, initial)[-1] / 1e4


def indicateurs(y, mu, s):
    e = np.asarray(y) - np.asarray(mu)
    if np.min(s) <= 0 or not np.isfinite(s).all():
        raise ValueError("Volatilité invalide.")
    return np.mean(np.abs(np.asarray(s) - np.abs(e))), np.mean(np.log(s * s) + (e / s) ** 2)

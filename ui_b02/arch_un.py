"""ARCH(1) en deux étapes. L’estimation ne reçoit que les rendements Train."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .comparaison import calendrier, aligner, valeurs
from .diagnostic_arch import ORDRE, ajuster_ar
from .volatilite import historique


@dataclass(frozen=True)
class Modele:
    beta: tuple
    omega: float
    alpha: float
    n_residus: int
    iterations: int


def estimer(erreurs):
    """Quasi-vraisemblance gaussienne conditionnelle, première erreur donnée."""
    from scipy.optimize import minimize

    e = valeurs(erreurs)
    if e.ndim != 1 or len(e) < 30 or np.ptp(e**2) == 0:
        raise ValueError("Les résidus ARCH sont insuffisants ou constants.")
    # Normalisation numérique interne. Le résultat revient en rendements décimaux.
    facteur = np.mean(e**2)
    y = e**2 / facteur

    def perte(b):
        h = b[0] + b[1] * y[:-1]
        diff = (1 - y[1:] / h) / h
        return 0.5 * np.mean(np.log(h) + y[1:] / h), 0.5 * np.array(
            [diff.mean(), np.mean(diff * y[:-1])]
        )

    candidats = []
    for a in (0.1, 0.5, 0.85):
        sol = minimize(
            perte,
            [1 - a, a],
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-10, None), (0, 0.999999)],
            options=dict(ftol=1e-14, gtol=1e-10, maxiter=400),
        )
        if sol.success and np.isfinite(sol.fun) and np.isfinite(sol.x).all():
            candidats.append(sol)
    if not candidats:
        raise ValueError("L’optimisation ARCH(1) n’a pas convergé.")
    sol = min(candidats, key=lambda s: s.fun)
    return float(sol.x[0] * facteur), float(sol.x[1]), int(sol.nit)


def entrainer(train):
    t, beta = ajuster_ar(train)
    e = t.Erreur_AR.iloc[ORDRE:].to_numpy()
    w, a, n = estimer(e)
    return Modele(tuple(beta), w, a, len(e), n)


def variance(m, e):
    if not (np.isfinite(m.omega) and m.omega > 0 and 0 <= m.alpha < 1):
        raise ValueError("Paramètres ARCH incompatibles avec l’exercice.")
    return m.omega + m.alpha * valeurs(e) ** 2


def prevoir(m, train, validation):
    base = calendrier(validation)
    p = historique(train, validation)
    x = p.Rendement
    # À t, l'ajustement de r_t utilise t−1,...,t−10. Celui de r_{t+1} inclut r_t.
    mu = sum(b * x.shift(j) for j, b in enumerate(m.beta[1:], 1)) + m.beta[0]
    d = base.copy()
    d["Rendement_t"] = d.Date.map(x)
    d["Moyenne_t"] = d.Date.map(mu)
    d["Erreur_t"] = d.Rendement_t - d.Moyenne_t
    d["Omega"] = m.omega
    d["Alpha"] = m.alpha
    d["Contribution"] = m.alpha * d.Erreur_t**2
    d["Variance"] = variance(m, d.Erreur_t)
    d["Sigma_ARCH"] = np.sqrt(d.Variance)
    d["Historique_20"] = d.Date.map(p.Vol_20)
    d["Prevision_AR"] = d.Target_Date.map(mu)
    d["Erreur_cible"] = d.Realise - d.Prevision_AR
    d["Z"] = d.Erreur_cible / d.Sigma_ARCH
    valeurs(d.drop(columns=["Date", "Target_Date"]))
    return d


def archive(d, table):
    """Prévisions RF + ARCH archivées, sans en déduire des paramètres."""
    t = table.loc[(table.Modele == "random_forest") & (table.Risque == "ARCH(1)")]
    val = aligner(d, t, {"Sigma": "Sigma_RF_ARCH", "Prevision": "Prevision_RF"})
    if (val["Sigma_RF_ARCH"] <= 0).any():
        raise ValueError("Volatilité RF + ARCH non positive.")
    return d.assign(**val)


def scenario(m, choc):
    """Effet de l’erreur connue sur la prochaine séance, puis prévisions à horizons croissants."""
    v = [float(variance(m, choc))]
    for _ in range(9):
        v.append(m.omega + m.alpha * v[-1])
    return pd.DataFrame(
        {
            "Horizon": range(1, 11),
            "Choc": choc,
            "Variance_prevue": v,
            "Racine_variance": np.sqrt(v),
            "Vol_long_terme": np.sqrt(m.omega / (1 - m.alpha)),
        }
    )

"""Diagnostic rétrospectif IWM. Les séries sont indexées par date de réalisation."""

import numpy as np
import pandas as pd
from .comparaison import valeurs

ORDRE = 10
RETARDS = (5, 10, 20)
SEUILS = (0.01, 0.05, 0.10)
SERIES = {
    "Rendement": "Rendements IWM",
    "Erreur_AR": "Résidus AR(10)",
    "Erreur_RF": "Erreurs Random Forest",
    "Standardisee": "Erreurs RF standardisées par GARCH",
}


def apprentissage(train):
    return ajuster_ar(train)[0]


def ajuster_ar(train):
    """Modèle de moyenne pédagogique, ajusté exclusivement sur les rendements Train."""
    t = train.sort_values("Date").reset_index(drop=True)
    if (
        len(t) != 1257
        or t.Date.isna().any()
        or not t.Date.is_unique
        or not t.Date.dt.year.between(2018, 2022).all()
    ):
        raise ValueError("Le diagnostic attend les 1 257 séances de Train entre 2018 et 2022.")
    r = valeurs(t.IWM_Return)
    prix = valeurs(t.IWM_Close)
    if (prix <= 0).any() or not np.allclose(np.diff(np.log(prix)), r[1:], rtol=0, atol=1e-9):
        raise ValueError("Rendements Train incompatibles avec les clôtures.")
    # Une constante et les dix rendements précédents. Les poids utilisent tout Train.
    x = np.column_stack(
        [np.ones(len(t) - ORDRE)] + [r[ORDRE - j : len(t) - j] for j in range(1, ORDRE + 1)]
    )
    y = r[ORDRE:]
    beta, _, rang, _ = np.linalg.lstsq(x, y, rcond=None)
    if rang != ORDRE + 1:
        raise ValueError("Impossible d’ajuster le modèle AR sur cette série.")
    u = pd.DataFrame({"Date": t.Date, "Rendement": r})
    u.loc[ORDRE:, "Ajustement_AR"] = x @ beta
    u["Erreur_AR"] = u.Rendement - u.Ajustement_AR
    return u, beta


def validation(d):
    """Les erreurs et leurs diviseurs portent sur les mêmes 501 séances cibles."""
    if (
        len(d) != 501
        or not d.Target_Date.is_monotonic_increasing
        or not d.Target_Date.is_unique
        or not d.Target_Date.dt.year.isin([2023, 2024]).all()
        or not (d.Date < d.Target_Date).all()
    ):
        raise ValueError("Calendrier de validation incorrect.")
    valeurs(d[["Realise", "Prevision", "Sigma"]])
    if (d.Sigma <= 0).any():
        raise ValueError("Sigma doit être strictement positif.")
    u = (
        d[["Target_Date", "Date", "Realise", "Prevision", "Sigma"]]
        .rename(
            columns={
                "Target_Date": "Date",
                "Date": "Decision",
                "Realise": "Rendement",
                "Prevision": "Prevision_RF",
            }
        )
        .reset_index(drop=True)
    )
    u["Erreur_RF"] = u.Rendement - u.Prevision_RF
    u["Standardisee"] = u.Erreur_RF / u.Sigma
    return u


def serie(u, cle):
    s = u[cle].iloc[ORDRE:] if cle == "Erreur_AR" else u[cle]
    x = valeurs(s)
    if len(x) < 2 * max(RETARDS) + 1 or np.ptp(x) == 0 or np.ptp(x**2) == 0:
        raise ValueError("Série trop courte ou sans variation pour le diagnostic.")
    return x


def correlogramme(x):
    """ACF empirique avec dénominateur fixe. Le retard zéro est exclu."""

    def acf(v):
        centre = v - v.mean()
        denom = centre @ centre
        if denom == 0:
            raise ValueError("ACF indéfinie pour une série constante.")
        return [(centre[j:] @ centre[:-j]) / denom for j in range(1, 21)]

    return pd.DataFrame(
        {
            "Retard": range(1, 21),
            "ACF": acf(x),
            "ACF_carre": acf(x**2),
            "Repere_95": 1.96 / np.sqrt(len(x)),
        }
    )


def test_lm(x, q, ddof=0):
    """LM avec constante et correction explicite des paramètres ajustés sur l’échantillon."""
    from scipy.stats import chi2

    if q not in RETARDS or ddof not in (0, ORDRE + 1):
        raise ValueError("Réglage ARCH-LM invalide.")
    v = valeurs(x) ** 2
    n = len(v) - q
    if n <= max(q + 1, ddof) or np.ptp(v[q:]) == 0:
        raise ValueError("Variabilité ou nombre de résidus insuffisant.")
    y = v[q:]
    a = np.column_stack([np.ones(n)] + [v[q - j : len(v) - j] for j in range(1, q + 1)])
    b, _, rang, _ = np.linalg.lstsq(a, y, rcond=None)
    if rang != q + 1:
        raise ValueError("Régression auxiliaire de rang insuffisant.")
    residu = y - a @ b
    r2 = np.clip(1 - (residu @ residu) / np.sum((y - y.mean()) ** 2), 0, 1)
    lm = (n - ddof) * r2
    return dict(
        N=len(x), Retards=q, N_utile=n, Correction=ddof, R2=r2, LM=lm, p_value=chi2.sf(lm, q)
    )


def diagnostics(u, q, seuil):
    if seuil not in SEUILS:
        raise ValueError("Seuil statistique inconnu.")
    lignes = []
    for cle in ("Erreur_AR", "Erreur_RF", "Standardisee"):
        if cle not in u:
            continue
        x = serie(u, cle)
        resultat = test_lm(x, q, ORDRE + 1 if cle == "Erreur_AR" else 0)
        lignes.append(
            dict(
                Serie=SERIES[cle],
                Debut=u.Date.iloc[-len(x)],
                Fin=u.Date.iloc[-1],
                **resultat,
                Seuil=seuil,
                Rejet=resultat["p_value"] < seuil
            )
        )
    return pd.DataFrame(lignes)


def regroupement(u):
    t = u[["Date", "Rendement"]].copy()
    t["Carre"] = t.Rendement**2
    t["Moyenne_carres_20"] = t.Carre.rolling(20).mean()
    fin = int(t.Moyenne_carres_20.idxmax())
    return t, fin - 19, fin

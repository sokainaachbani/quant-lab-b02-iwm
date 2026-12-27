"""Risque B02, calculs sur les clôtures ajustées. Les rendements restent en décimal."""

import numpy as np
import pandas as pd
from .comparaison import calendrier, aligner, valeurs

HORIZONS = (5, 10, 20, 60)
CHAMPS = ("Prevision", "Sigma", "VaR_95", "ES_95", "VaR_99", "ES_99", "IWM_Vol_20")


def synthese(validation, archive):
    d = calendrier(validation)
    d = d.assign(**aligner(d, archive, {k: k for k in CHAMPS}))
    if (d.Sigma <= 0).any() or (d.IWM_Vol_20 < 0).any():
        raise ValueError("Volatilité invalide dans le fichier de risque.")
    d["Perte"] = -d.Realise
    for niveau in (95, 99):
        seuil = d[f"VaR_{niveau}"]
        if (d[f"ES_{niveau}"] < seuil).any():
            raise ValueError("ES inférieure à la VaR du même niveau.")
        d[f"Depassement_{niveau}"] = d.Perte > seuil
    return d


def historique(train, validation):
    """60 rendements dès la première décision grâce aux 60 clôtures précédentes."""
    t = train.sort_values("Date").tail(max(HORIZONS))
    if (
        len(t) != max(HORIZONS)
        or t.Date.isna().any()
        or not t.Date.is_unique
        or not t.Date.dt.year.eq(2022).all()
    ):
        raise ValueError("Il faut les 60 dernières clôtures distinctes de 2022.")
    v = validation.sort_values("Date")
    p = pd.concat([t, v], ignore_index=True)[["Date", "IWM_Close"]].copy()
    if not p.Date.is_unique or not p.Date.is_monotonic_increasing:
        raise ValueError("Dates invalides ou chevauchement des périodes.")
    prix = valeurs(p.IWM_Close)
    if (prix <= 0).any():
        raise ValueError("Clôture IWM non positive.")
    p["IWM_Close"] = prix
    p["Precedente"] = p.IWM_Close.shift()
    p["Rendement"] = np.log(p.IWM_Close / p.Precedente)
    if "IWM_Return" in train and "IWM_Return" in validation:
        r = pd.concat([t.IWM_Return, v.IWM_Return], ignore_index=True)
        if not np.allclose(valeurs(r.iloc[1:]), p.Rendement.iloc[1:], atol=1e-9, rtol=0):
            raise ValueError("Les rendements IWM ne correspondent pas aux clôtures.")
    for n in HORIZONS:
        p[f"Vol_{n}"] = p.Rendement.rolling(n, min_periods=n).std(ddof=1)
    return p.set_index("Date")


def glissantes(p, d):
    """Joindre la mesure historique à t et la prévision de t+1 faite à t."""
    cols = ["Rendement", *[f"Vol_{n}" for n in HORIZONS]]
    a = d[["Date", "Target_Date", "Sigma"]].join(p[cols], on="Date", validate="one_to_one")
    if not np.allclose(valeurs(a.Vol_20), d.IWM_Vol_20, rtol=0, atol=1e-10):
        raise ValueError("La volatilité historique à 20 séances diffère de celle du D06.")
    valeurs(a[cols])
    return a


def fenetre(p, date, n):
    if n not in HORIZONS:
        raise ValueError("Fenêtre non proposée.")
    f = p.loc[:date, ["Precedente", "IWM_Close", "Rendement"]].tail(n).copy()
    if len(f) != n or f.index[-1] != date:
        raise ValueError("Fenêtre de rendements incomplète.")
    r = valeurs(f.Rendement)
    moyenne = r.mean()
    f["Ecart"] = r - moyenne
    f["Carre"] = f.Ecart**2
    variance = f.Carre.sum() / (n - 1)
    return f.reset_index(), moyenne, variance

"""Références et simulations de l'application."""

import pandas as pd
import numpy as np
from src.backtest import run_backtest
from src.risk import VOLS, PARAMS, reglage, indicateurs, construire_rf
from src.performance import compute_metrics
from .commun import lire, MARCHE, RISQUE, BT, RACINE
from .comparaison import calendrier, aligner, ML, valeurs
from .arbres import configuration
from .lineaires import MANIFESTE

TRAIN_ML = "data/processed/ml_splits/train_features.csv"
RF = "Random Forest"
G = "GARCH(1,1)"
A = "ARCH(1)"


def params_rf():
    return configuration((RACINE / MANIFESTE).read_text(encoding="utf-8"), "random_forest")


def base_d06():
    v = lire(MARCHE).sort_values("Date")
    base = calendrier(v)
    r = lire(RISQUE).sort_values("Target_Date").reset_index(drop=True)
    aligner(base, r, {"Sigma": "Sigma", "Prevision": "Prevision"})
    if (r.Sigma <= 0).any() or not r.Regime.isin(["High", "Low"]).all():
        raise ValueError("Risque ou régime incorrect.")
    cours = v.set_index("Date")
    base["Regime"] = r.Regime
    base["Close_t"] = base.Date.map(cours.IWM_Close)
    base["Open_t1"] = base.Target_Date.map(cours.IWM_Open)
    base["Close_t1"] = base.Target_Date.map(cours.IWM_Close)
    if not (valeurs(base[["Close_t", "Open_t1", "Close_t1"]]) > 0).all():
        raise ValueError("Cours non valides.")
    base["Prevision_simple"] = np.expm1(r.Prevision)
    base["Sigma"] = r.Sigma
    return base


def simuler_validation(nom=RF, risque=G, mult=1, essais=None):
    b = base_d06()
    if nom in (essais or {}):
        b["Prevision_simple"] = np.expm1(valeurs(essais[nom]))
    elif (nom, risque) != (RF, G):
        code = next(k for k, v in ML.items() if v == nom)
        t = lire(VOLS)
        q = t[(t.Modele == code) & (t.Risque == risque)]
        s = aligner(b, q, {"Prevision": "mu", "Sigma": "s"})
        b["Prevision_simple"] = np.expm1(s["mu"])
        b["Sigma"] = s["s"]
    j = run_backtest(b, cost_multiplier=mult)
    if risque == A and nom not in (essais or {}):
        j["Reason"] = j.Reason.str.replace("selon GARCH", "selon ARCH", regex=False)
    if (nom, risque) == (RF, G) and not essais:
        g = lire(BT + "journal_costs_validation.csv")
        g = g[(g.Strategy == "RF + GARCH") & (g.Cost_x == mult)].reset_index(drop=True)
        if (
            len(j) != len(g)
            or not np.array_equal(j.Quantity, g.Quantity)
            or not np.allclose(j.Equity, g.Equity, atol=1e-6, rtol=0)
        ):
            raise ValueError("Le calcul local diffère du journal D06.")
    return j


def bilan_risque():
    q = lire(VOLS)
    b = calendrier(lire(MARCHE))
    rows = []
    for (modele, risque), g in q.groupby(["Modele", "Risque"]):
        t = aligner(b, g, {"Prevision": "mu", "Sigma": "s"})
        mae, ql = indicateurs(b.Realise, t["mu"], t["s"])
        rows.append(dict(Modèle=ML[modele], Risque=risque, MAE=mae, QLIKE=ql, Séances=len(g)))
    return pd.DataFrame(rows).sort_values(["Modèle", "Risque"])


def stats(j, regime="Global"):
    t = j if regime == "Global" else j[j.Regime == regime]
    return compute_metrics(t)

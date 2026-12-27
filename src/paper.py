"""Portefeuille fictif local. Aucune connexion à un courtier."""

from pathlib import Path
import json
import sqlite3
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    nearest_workday,
    USMartinLutherKingJr,
    USPresidentsDay,
    GoodFriday,
    USMemorialDay,
    USLaborDay,
    USThanksgivingDay,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay
from src.strategy import generate_signal, INITIAL_CAPITAL
from src.backtest import run_backtest, order_size
from src.features import create_features, get_feature_columns
from src.risk import suite

VERSION = "B02-P1"
COLS = ["Date", "IWM_Open", "IWM_Close", "SPY_Close"]
DEBUT = pd.Timestamp("2026-11-02")


class Bourse(AbstractHolidayCalendar):
    rules = [
        Holiday("Nouvel an", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Noël", month=12, day=25, observance=nearest_workday),
    ]


SEANCE = CustomBusinessDay(calendar=Bourse())


def cloture_disponible():
    ny = pd.Timestamp.now(tz="America/New_York")
    # Marge prudente pour récupérer des barres journalières terminées.
    return ny.tz_localize(None).normalize() - pd.Timedelta(days=int(ny.hour < 17))


def controle(df, limite=None):
    if not set(COLS).issubset(df.columns):
        raise ValueError("Colonnes requises · " + ", ".join(COLS))
    p = df[COLS].copy().reset_index(drop=True)
    p["Date"] = pd.to_datetime(p.Date, format="%Y-%m-%d", errors="coerce")
    limite = cloture_disponible() if limite is None else pd.Timestamp(limite)
    if len(p) < 21 or p.Date.isna().any() or not p.Date.between(DEBUT, limite).all():
        raise ValueError(
            "Il faut au moins 21 clôtures depuis le 02/11/2026, sans date future ou incomplète."
        )
    if not pd.DatetimeIndex(p.Date).equals(pd.date_range(DEBUT, p.Date.iloc[-1], freq=SEANCE)):
        raise ValueError(
            "Séances manquantes, dupliquées, hors marché ou non ordonnées depuis le 02/11/2026."
        )
    for champ in COLS[1:]:
        x = pd.to_numeric(p[champ], errors="coerce")
        if not np.isfinite(x).all() or not x.between(0.01, 1e7).all():
            raise ValueError("Cours manquant ou invalide · " + champ)
        p[champ] = x.astype(float)
    return p


def telecharger(chargeur=None):
    if chargeur is None:
        import yfinance

        chargeur = yfinance.download
    tableaux = []
    for symbole in ["IWM", "SPY"]:
        q = chargeur(
            symbole,
            start="2026-11-02",
            end=(cloture_disponible() + pd.Timedelta(days=1)).date().isoformat(),
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=12,
        )
        if q is None or q.empty:
            raise ValueError("Cours indisponibles pour " + symbole)
        if isinstance(q.columns, pd.MultiIndex):
            q = q.xs(symbole, axis=1, level=1)
        q = q[["Open", "Close"] if symbole == "IWM" else ["Close"]].add_prefix(symbole + "_")
        q.index = pd.DatetimeIndex(q.index).tz_localize(None)
        tableaux.append(q)
    return controle(pd.concat(tableaux, axis=1).rename_axis("Date").reset_index())


def previsions(p, foret, par, seuil):
    t = p.copy()
    for actif in ["IWM", "SPY"]:
        t[actif + "_Return"] = np.log(t[actif + "_Close"] / t[actif + "_Close"].shift())
    t["Split"] = "paper"
    t = create_features(t).iloc[20:].reset_index(drop=True)
    mu = foret.predict(t[get_feature_columns()].to_numpy(float))
    w, a, b, _ = par
    # Le premier signal disponible après 20 rendements utilise la variance stationnaire.
    h = suite(par, t.IWM_Return.to_numpy()[1:] - mu[:-1], w / (1 - a - b))
    t["Prevision_simple"] = np.expm1(mu)
    t["Sigma"] = np.sqrt(h)
    t["Regime"] = np.where(t.IWM_Vol_20 > seuil, "High", "Low")
    t["Close_t"] = t.IWM_Close
    t["Open_t1"] = t.IWM_Open.shift(-1)
    t["Close_t1"] = t.IWM_Close.shift(-1)
    return t[
        [
            "Date",
            "Target_Date",
            "Close_t",
            "Open_t1",
            "Close_t1",
            "Prevision_simple",
            "Sigma",
            "Regime",
        ]
    ]


def simuler(t, gel):
    q = t[t.Date > pd.Timestamp(gel)].reset_index(drop=True)
    if q.empty:
        raise ValueError("Aucune séance complète après le gel et les 20 rendements initiaux.")
    j = run_backtest(q.iloc[:-1]) if len(q) > 1 else pd.DataFrame()
    r = q.iloc[-1]
    cash, parts = (
        (INITIAL_CAPITAL, 0) if j.empty else (float(j.Cash.iloc[-1]), int(j.Shares.iloc[-1]))
    )
    poids = parts * r.Close_t / (cash + parts * r.Close_t)
    d = generate_signal(r.Prevision_simple, r.Sigma, poids)
    estime = order_size(d["Signal"], d["Target_Weight"], cash, parts, r.Close_t, 0.001)
    en_attente = dict(
        Date=r.Date,
        Target_Date=r.Date + SEANCE,
        Signal=d["Signal"],
        Reason=d["Reason"],
        Target_Weight=d["Target_Weight"],
        Weight_t=poids,
        Prevision_simple=r.Prevision_simple,
        Sigma=r.Sigma,
        Regime=r.Regime,
        Estimation_delta=estime,
    )
    return j, en_attente


def ecritures(j, attente, version, source, gel):
    complet = j.assign(Etat="Clôturé")
    a = pd.concat([complet, pd.DataFrame([attente]).assign(Etat="En attente")], ignore_index=True)
    for c, v in (("Version", version), ("Source", source), ("Gel", str(gel))):
        a[c] = v
    return a


def charger(path):
    if not Path(path).exists():
        return None
    with sqlite3.connect(path) as cn:
        if not cn.execute("SELECT 1 FROM sqlite_master WHERE name='sessions'").fetchone():
            return None
        row = cn.execute("SELECT contenu FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else None


def enregistrer(path, p, gel, source, journal):
    """Les entrées et les décisions passées restent vérifiables à chaque extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lignes = json.loads(journal.to_json(orient="records", date_format="iso", double_precision=15))
    prix = json.loads(p.to_json(orient="records", date_format="iso", double_precision=15))
    stamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(path, timeout=8) as cn:
        cn.execute(
            "CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, contenu TEXT NOT NULL)"
        )
        cn.execute("BEGIN IMMEDIATE")
        row = cn.execute("SELECT contenu FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
        ancien = json.loads(row[0]) if row else None
        if ancien:
            if (ancien["version"], ancien["gel"], ancien["source"]) != (VERSION, str(gel), source):
                raise ValueError("Version, source et gel doivent rester identiques.")
            n = len(ancien["prix"])
            if len(prix) <= n:
                raise ValueError("Aucune séance supplémentaire à enregistrer.")
            if ancien["prix"] != prix[:n]:
                raise ValueError(
                    "Historique modifié. Le journal conservé reste intact. Utilise un CSV sur la même base de prix ajustés."
                )
            for i, old in enumerate(ancien["journal"]):
                if i >= len(lignes):
                    raise ValueError("Journal incomplet.")
                for k, v in old.items():
                    if v is None or k in (
                        "Etat",
                        "Estimation_delta",
                        "Enregistre_UTC",
                        "Cloture_UTC",
                    ):
                        continue
                    nouveau = lignes[i].get(k)
                    if nouveau != v and not (
                        isinstance(v, (float, int))
                        and isinstance(nouveau, (float, int))
                        and abs(nouveau - v) < 1e-9
                    ):
                        raise ValueError(
                            "Une décision antérieure diffère. Aucun changement enregistré."
                        )
        for i, l in enumerate(lignes):
            old = ancien["journal"][i] if ancien and i < len(ancien["journal"]) else {}
            l["Enregistre_UTC"] = old.get("Enregistre_UTC", stamp)
            l["Cloture_UTC"] = (old.get("Cloture_UTC") or stamp) if l["Etat"] == "Clôturé" else None
        obj = dict(
            gel=str(gel),
            source=source,
            version=VERSION,
            prix=prix,
            journal=lignes,
            horodatage=stamp,
        )
        cn.execute("INSERT INTO sessions(contenu) VALUES(?)", (json.dumps(obj, allow_nan=False),))
    return obj

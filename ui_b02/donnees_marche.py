"""Contrôles du D02 et relecture facultative de Yahoo Finance, sans écriture sur disque."""

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import numpy as np

TITRES = ("IWM", "SPY")
CHAMPS = ("Open", "High", "Low", "Close", "Volume")
COLONNES = [f"{a}_{champ}" for a in TITRES for champ in CHAMPS]
PERIODES = {
    "Validation": ("validation.csv", "2023-01-03", "2024-12-31"),
    "Train": ("train.csv", "2018-01-04", "2022-12-30"),
}


def verifier_cours(table, periode):
    """Refuser les anomalies bloquantes avant de construire les graphiques."""
    _, debut, fin = PERIODES[periode]
    manquantes = sorted(set(["Date", *COLONNES]) - set(table.columns))
    if manquantes:
        raise ValueError("Colonnes absentes · " + ", ".join(manquantes))
    d = table.loc[:, ["Date", *COLONNES]].copy()
    d["Date"] = pd.to_datetime(d.Date, errors="coerce")
    if d.empty or d.Date.isna().any() or not d.Date.is_unique:
        raise ValueError("Données vides, dates absentes ou dupliquées.")
    if not d.Date.between(pd.Timestamp(debut), pd.Timestamp(fin)).all():
        raise ValueError(f"Dates en dehors de la période {periode}.")
    if (d.Date.dt.day_of_week >= 5).any() or (d.Date != d.Date.dt.normalize()).any():
        raise ValueError("Dates non journalières ou séances le week-end.")
    for champ in COLONNES:
        d[champ] = pd.to_numeric(d[champ], errors="coerce")
    if not np.isfinite(d[COLONNES].to_numpy(dtype=float)).all():
        raise ValueError("Prix ou volumes manquants, infinis ou non numériques.")
    for a in TITRES:
        o, h, l, c, v = [d[f"{a}_{col}"] for col in CHAMPS]
        erreur = (l <= 0) | (l > o) | (l > c) | (h < c) | (h < o) | (v < 0)
        if erreur.any():
            date = d.loc[erreur, "Date"].iloc[0].strftime("%d/%m/%Y")
            raise ValueError(f"Prix incohérent ou volume négatif pour {a} le {date}.")
    return d.sort_values("Date").reset_index(drop=True)


def alertes(d, actif):
    """Repères exploratoires uniquement. Conserver toutes les séances valides."""
    r = d[f"{actif}_Close"].pct_change()
    v = d[f"{actif}_Volume"]
    masque = (r.abs() > 0.10) | (v < v.median() * 0.01) | (v == 0)
    return pd.DataFrame({"Date": d.Date, "Rendement (%)": 100 * r, "Volume": v})[masque]


def acquisition(racine):
    try:
        fichier = Path(racine) / "data/raw/metadata.json"
        infos = json.loads(fichier.read_text(encoding="utf-8-sig"))
        instant = pd.to_datetime(infos["acquisition_datetime_utc"], utc=True)
        return instant.strftime("%d/%m/%Y à %H h %M UTC")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "date non renseignée dans les métadonnées"


def telecharger(periode, reference, chargeur=None):
    """Télécharger uniquement la fenêtre choisie. L'intervalle de fin est exclusif."""
    if chargeur is None:
        import yfinance as yf

        chargeur = yf.download
    debut = reference.Date.min()
    fin = reference.Date.max() + pd.Timedelta(days=1)
    tables = []
    for actif in TITRES:
        t = chargeur(
            actif,
            start=debut.date().isoformat(),
            end=fin.date().isoformat(),
            auto_adjust=True,
            progress=False,
            threads=False,
            interval="1d",
            timeout=12,
        )
        if t is None or t.empty:
            raise ValueError(f"Aucune donnée reçue pour {actif}.")
        if isinstance(t.columns, pd.MultiIndex):
            t = t.xs(actif, axis=1, level=1)
        t = t.loc[:, list(CHAMPS)].add_prefix(actif + "_")
        t.index = pd.DatetimeIndex(t.index).tz_localize(None)
        if not t.index.is_unique or set(t.index) != set(reference.Date):
            raise ValueError(f"Séances de {actif} différentes de la sélection locale.")
        tables.append(t)
    fusion = pd.concat(tables, axis=1).rename_axis("Date").reset_index()
    return verifier_cours(fusion, periode), datetime.now(timezone.utc)

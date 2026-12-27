import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from src.data import START_DATE, TICKERS
from src.freeze_paper import build_config


# ============================================================
# D08 - PAPER TRADING
# Collecte des donnees reelles IWM et SPY
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "data" / "paper_trading"

COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# ============================================================
# 1. Lecture des fichiers JSON
# ============================================================

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


# ============================================================
# 2. Identification des seances boursieres cloturees
# ============================================================

def closed_sessions(now):

    # Calendrier du marche americain
    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=START_DATE,
        end_date=now.date()
    )

    # Marge de 30 minutes apres la cloture
    # pour laisser le temps aux donnees d'etre publiees
    cutoff = now - pd.Timedelta(minutes=30)

    # Conservation des seances terminees
    sessions = schedule.loc[
        schedule["market_close"] <= cutoff
    ]

    return sessions


# ============================================================
# 3. Telechargement des donnees
# ============================================================

def download(ticker, sessions):

    # La date de fin yfinance est exclusive
    end = (
        sessions.index[-1]
        + pd.Timedelta(days=1)
    ).date().isoformat()

    print(f"\nTelechargement de {ticker}...")

    df = yf.download(
        ticker,
        start=START_DATE,
        end=end,
        interval="1d",
        auto_adjust=True,
        multi_level_index=False,
        ignore_tz=True,
        progress=False,
        threads=False,
        timeout=30
    )

    # Verification du telechargement
    if df is None or df.empty:
        raise ValueError(
            f"{ticker} : aucune donnee recue."
        )

    # Conservation des colonnes utilisees dans le D02
    df = df[COLS].copy().sort_index()

    df.index = pd.to_datetime(
        df.index
    ).normalize()

    df.index.name = "Date"

    # ========================================================
    # 4. Verification des doublons
    # ========================================================

    if df.index.has_duplicates:
        raise ValueError(
            f"{ticker} : dates dupliquees."
        )

    # ========================================================
    # 5. Verification du calendrier boursier
    # ========================================================

    if df.index.tolist() != sessions.index.tolist():
        missing = sessions.index.difference(
            df.index
        )
        extra = df.index.difference(
            sessions.index
        )
        raise ValueError(
            f"{ticker} : dates absentes "
            f"{list(missing[:5])}, "
            f"dates inattendues "
            f"{list(extra[:5])}"
        )

    # ========================================================
    # 6. Verification des valeurs manquantes et infinies
    # ========================================================

    if not np.isfinite(
        df.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{ticker} : valeurs manquantes ou infinies."
        )

    # ========================================================
    # 7. Contrôle OHLCV sans modifier les prix reçus
    tol = 1e-10  # USD, uniquement pour les écarts d'arrondi
    prices = df[["Open", "High", "Low", "Close"]]
    gap_high = prices.max(axis=1) - df["High"]
    gap_low = df["Low"] - prices.min(axis=1)

    bad = (
        (prices <= 0).any(axis=1)
        | (df["Volume"] <= 0)
        | (gap_high > tol)
        | (gap_low > tol)
    )

    if bad.any():
        details = df.assign(Ecart_High=gap_high, Ecart_Low=gap_low)
        print(details.loc[bad].head(10).to_string(float_format="{:.17g}".format))
        raise ValueError(f"{ticker} : {bad.sum()} séance(s) OHLCV invalide(s).")

    rounded = (gap_high > 0) | (gap_low > 0)
    if rounded.any():
        print(f"{ticker} : {rounded.sum()} écart(s) sous la tolérance.")
        print(f"Écart maximal : {max(gap_high.max(), gap_low.max()):.3e} USD")

    print(f"[OK] {ticker} : OHLCV vérifiés.")
    return df


# ============================================================
# 8. Fonction principale de collecte
# ============================================================

def main():

    print("=" * 70)
    print("D08 - COLLECTE DES DONNEES REELLES")
    print("=" * 70)

    # --------------------------------------------------------
    # A. Verification de la strategie gelee
    # --------------------------------------------------------

    frozen = read_json(
        ROOT / "configs" / "paper_trading.json"
    )

    if frozen["config"] != build_config():
        raise ValueError(
            "Ecart avec le gel D08. Collecte interrompue."
        )

    print("\n[OK] Strategie gelee inchangee.")

    # --------------------------------------------------------
    # B. Verification des conventions du D02
    # --------------------------------------------------------

    raw = read_json(
        ROOT / "data" / "raw" / "metadata.json"
    )

    if (
        set(TICKERS) != {"IWM", "SPY"}
        or "auto_adjust=True" not in raw["adjustment"]
    ):
        raise ValueError(
            "Verifier les instruments et ajustements du D02."
        )

    print("[OK] Configuration compatible avec le D02.")

    # --------------------------------------------------------
    # C. Date actuelle et date du gel
    # --------------------------------------------------------

    now = pd.Timestamp.now(tz="UTC")

    freeze = pd.Timestamp(
        frozen["frozen_at_utc"]
    )

    if now < freeze:
        raise ValueError(
            "Horloge anterieure au gel."
        )

    print("\n1. INFORMATIONS GENERALES")

    print("Date actuelle UTC :", now)

    print("Date du gel UTC :", freeze)

    print("Source : Yahoo Finance")

    print("Instruments :", TICKERS)

    print("Ajustement : auto_adjust=True")

    # --------------------------------------------------------
    # D. Determination de la derniere seance cloturee
    # --------------------------------------------------------

    sessions = closed_sessions(now)

    last = sessions.index[-1].date().isoformat()

    print(
        "Derniere seance attendue :",
        last
    )

    print(
        "Nombre de seances attendues :",
        len(sessions)
    )

    # --------------------------------------------------------
    # E. Telechargement des deux instruments
    # --------------------------------------------------------

    print("\n2. TELECHARGEMENT ET VERIFICATION")

    frames = {}

    for ticker in TICKERS:
        frames[ticker] = download(
            ticker,
            sessions
        )
        old = pd.Timestamp(
            raw["files"][ticker]["last_date"]
        )
        print(
            "Premiere date :",
            frames[ticker].index.min().date()
        )
        print(
            "Derniere date :",
            frames[ticker].index.max().date()
        )
        print(
            "Nombre total de seances :",
            len(frames[ticker])
        )
        print(
            "Nouvelles seances apres le D02 :",
            int((sessions.index > old).sum())
        )
        print("\nDernieres observations :")
        print(
            frames[ticker].tail(3).to_string()
        )

    # --------------------------------------------------------
    # F. Verification de la synchronisation
    # --------------------------------------------------------

    if not frames["IWM"].index.equals(
        frames["SPY"].index
    ):
        raise ValueError(
            "Dates IWM et SPY non synchronisees."
        )

    print("\n[OK] IWM et SPY synchronises.")

    # ========================================================
    # 9. Creation d'une photographie horodatee
    # ========================================================

    stamp = pd.Timestamp.now(tz="UTC")

    folder = (
        OUT / "snapshots"
        / stamp.strftime("%Y%m%dT%H%M%S%fZ")
    )

    folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # ========================================================
    # 10. Preparation des metadonnees
    # ========================================================

    meta = {
        "source": "Yahoo Finance",
        "interval": "1d",
        "auto_adjust": True,
        "yfinance": yf.__version__,
        "calendar": "NYSE",
        "acquired_utc": stamp.isoformat(),
        "frozen_at_utc": freeze.isoformat(),
        "first_date":
            sessions.index[0].date().isoformat(),
        "last_date": last,
        "rows": len(sessions),
        "sessions_opened_after_freeze": int(
            (sessions["market_open"] > freeze).sum()
        ),
        "snapshot": folder.relative_to(OUT).as_posix(),
        "sha256": {}
    }

    # ========================================================
    # 11. Sauvegarde des fichiers CSV
    # ========================================================

    for ticker, df in frames.items():
        path = folder / f"{ticker}.csv"
        df.to_csv(
            path,
            date_format="%Y-%m-%d"
        )
        # Empreinte du fichier pour la tracabilite
        meta["sha256"][ticker] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        print(f"\n[OK] {ticker}.csv sauvegarde.")

    # ========================================================
    # 12. Sauvegarde des metadonnees
    # ========================================================

    text = json.dumps(
        meta,
        indent=4,
        ensure_ascii=False
    )

    # Metadonnees de la photographie
    (folder / "metadata.json").write_text(
        text,
        encoding="utf-8"
    )

    # Reference vers la derniere collecte valide
    temp = OUT / (folder.name + ".tmp")

    temp.write_text(
        text,
        encoding="utf-8"
    )

    temp.replace(
        OUT / "metadata.json"
    )

    # ========================================================
    # 13. Resume
    # ========================================================

    print("\n" + "=" * 70)
    print("RESUME DE LA COLLECTE D08")
    print("=" * 70)

    print("IWM :", len(frames["IWM"]), "seances")

    print("SPY :", len(frames["SPY"]), "seances")

    print("Derniere seance disponible :", last)

    print(
        "Seances cloturees ouvertes apres le gel :",
        meta["sessions_opened_after_freeze"]
    )

    print("Dossier de sauvegarde :", folder)

    print("\nCollecte terminee avec succes.")


# ============================================================
# 14. Execution
# ============================================================

if __name__ == "__main__":
    main()

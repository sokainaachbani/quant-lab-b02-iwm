"""
D02 - Données et audit
Projet : Quant Lab B02 - IWM
Source : Yahoo Finance
Instruments : IWM et SPY
Fréquence : journalière
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# 1. Configuration du projet
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"

TICKERS = ["IWM", "SPY"]

START_DATE = "2018-01-01"

# Yahoo Finance exclut la date de fin.
# Cette valeur permet donc d'inclure le 30 octobre 2026.
END_DATE = "2026-10-31"


# --------------------------------------------------
# 2. Fonction de téléchargement
# --------------------------------------------------

def download_data(ticker: str) -> pd.DataFrame:

    print(f"Téléchargement des données de {ticker}...")

    data = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            f"Aucune donnée reçue pour {ticker}."
        )

    # Gestion des colonnes MultiIndex éventuelles
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    expected_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    missing_columns = [
        col for col in expected_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes pour {ticker} : "
            f"{missing_columns}"
        )

    data = data[expected_columns].copy()

    # Conserver les dates des séances de marché
    data.index = pd.to_datetime(data.index).date
    data.index.name = "Date"

    data = data.sort_index()

    if data.index.has_duplicates:
        raise ValueError(
            f"Dates dupliquées détectées pour {ticker}."
        )

    return data


# --------------------------------------------------
# 3. Collecte et sauvegarde
# --------------------------------------------------

def collect_data():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "source": "Yahoo Finance",
        "instruments": TICKERS,
        "start_date": START_DATE,
        "end_date_exclusive": END_DATE,
        "frequency": "Daily",
        "adjustment": (
            "auto_adjust=True: OHLC prices adjusted "
            "by Yahoo Finance; volume is not adjusted."
        ),
        "acquisition_datetime_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "files": {}
    }

    for ticker in TICKERS:

        data = download_data(ticker)

        output_file = RAW_DIR / f"{ticker}.csv"

        data.to_csv(output_file)

        metadata["files"][ticker] = {
            "filename": f"{ticker}.csv",
            "first_date": str(data.index.min()),
            "last_date": str(data.index.max()),
            "number_of_rows": len(data),
            "columns": list(data.columns)
        }

        print(f"{ticker} sauvegardé : {output_file}")
        print(f"Nombre de lignes : {len(data)}")

    metadata_file = RAW_DIR / "metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nCollecte terminée.")
    print(f"Métadonnées sauvegardées : {metadata_file}")


# --------------------------------------------------
# 4. Point d'entrée
# --------------------------------------------------

if __name__ == "__main__":
    collect_data()

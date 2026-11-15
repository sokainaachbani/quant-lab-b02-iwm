
"""
D02 - Controle qualite des donnees
Projet : Quant Lab B02 - IWM

Controle les fichiers bruts IWM et SPY
ainsi que le fichier prepare IWM_SPY.csv.
"""

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. Chemins
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "reports" / "audit"

REPORT_FILE = AUDIT_DIR / "quality_report.csv"

results = []


# --------------------------------------------------
# 2. Enregistrer un resultat de controle
# --------------------------------------------------

def add_result(file_name, check, status, details):

    results.append({
        "file": file_name,
        "check": check,
        "status": status,
        "details": str(details)
    })


# --------------------------------------------------
# 3. Controle d'un fichier
# --------------------------------------------------

def audit_file(file_path, ticker_prefixes):

    file_name = file_path.name

    if not file_path.exists():
        add_result(
            file_name,
            "File existence",
            "ERROR",
            "Fichier introuvable"
        )
        return

    try:
        df = pd.read_csv(file_path)
    except Exception as error:
        add_result(
            file_name,
            "File reading",
            "ERROR",
            str(error)
        )
        return

    add_result(
        file_name,
        "File reading",
        "PASS",
        f"{len(df)} lignes chargees"
    )

    # Vérifier les colonnes obligatoires
    if "Date" not in df.columns:
        add_result(
            file_name,
            "Date column",
            "ERROR",
            "Colonne Date absente"
        )
        return

    # Vérifier les dates
    dates = pd.to_datetime(df["Date"], errors="coerce")

    invalid_dates = int(dates.isna().sum())

    add_result(
        file_name,
        "Invalid dates",
        "PASS" if invalid_dates == 0 else "ERROR",
        f"{invalid_dates} date(s) invalide(s)"
    )

    duplicate_dates = int(dates.dropna().duplicated().sum())

    add_result(
        file_name,
        "Duplicate dates",
        "PASS" if duplicate_dates == 0 else "ERROR",
        f"{duplicate_dates} date(s) dupliquee(s)"
    )

    if not dates.dropna().is_monotonic_increasing:
        add_result(
            file_name,
            "Date order",
            "WARNING",
            "Les dates ne sont pas dans l'ordre croissant"
        )
    else:
        add_result(
            file_name,
            "Date order",
            "PASS",
            "Dates dans l'ordre croissant"
        )

    # Définir les colonnes à contrôler selon le fichier
    for prefix in ticker_prefixes:

        columns = {
            "Open": f"{prefix}Open",
            "High": f"{prefix}High",
            "Low": f"{prefix}Low",
            "Close": f"{prefix}Close",
            "Volume": f"{prefix}Volume"
        }

        missing_columns = [
            column for column in columns.values()
            if column not in df.columns
        ]

        if missing_columns:
            add_result(
                file_name,
                f"{prefix}Required columns",
                "ERROR",
                f"Colonnes absentes : {missing_columns}"
            )
            continue

        # Convertir les colonnes numériques
        numeric_data = {}

        for name, column in columns.items():

            numeric_data[name] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            invalid_values = int(
                (numeric_data[name].isna() & df[column].notna()).sum()
            )

            add_result(
                file_name,
                f"{prefix}{name} numeric format",
                "PASS" if invalid_values == 0 else "ERROR",
                f"{invalid_values} valeur(s) non numerique(s)"
            )

        # Vérifier les valeurs manquantes
        missing_values = int(
            df[list(columns.values())].isna().sum().sum()
        )

        add_result(
            file_name,
            f"{prefix}Missing values",
            "PASS" if missing_values == 0 else "ERROR",
            f"{missing_values} valeur(s) manquante(s)"
        )

        open_price = numeric_data["Open"]
        high_price = numeric_data["High"]
        low_price = numeric_data["Low"]
        close_price = numeric_data["Close"]
        volume = numeric_data["Volume"]

        # Vérifier que les prix sont strictement positifs
        price_values = pd.concat(
            [open_price, high_price, low_price, close_price],
            axis=1
        )

        invalid_prices = int(
            (price_values <= 0).any(axis=1).sum()
        )

        add_result(
            file_name,
            f"{prefix}Positive prices",
            "PASS" if invalid_prices == 0 else "ERROR",
            f"{invalid_prices} ligne(s) avec prix nul ou negatif"
        )

        # Vérifier la cohérence OHLC
        valid_ohlc = (
            (high_price >= open_price)
            & (high_price >= close_price)
            & (high_price >= low_price)
            & (low_price <= open_price)
            & (low_price <= close_price)
        )

        invalid_ohlc = int((~valid_ohlc).sum())

        add_result(
            file_name,
            f"{prefix}OHLC consistency",
            "PASS" if invalid_ohlc == 0 else "ERROR",
            f"{invalid_ohlc} ligne(s) OHLC incoherente(s)"
        )

        # Vérifier les volumes
        negative_volume = int((volume < 0).sum())

        add_result(
            file_name,
            f"{prefix}Non-negative volume",
            "PASS" if negative_volume == 0 else "ERROR",
            f"{negative_volume} volume(s) negatif(s)"
        )

        # Signaler les variations journalières importantes
        daily_returns = close_price.pct_change()

        unusual_changes = int(
            (daily_returns.abs() > 0.10).sum()
        )

        add_result(
            file_name,
            f"{prefix}Daily price changes above 10%",
            "PASS" if unusual_changes == 0 else "WARNING",
            f"{unusual_changes} variation(s) superieure(s) a 10%, a examiner"
        )


# --------------------------------------------------
# 4. Lancer les controles
# --------------------------------------------------

def main():

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    print("Debut des controles qualite...")

    # Fichiers bruts
    audit_file(
        RAW_DIR / "IWM.csv",
        [""] 
    )

    audit_file(
        RAW_DIR / "SPY.csv",
        [""]
    )

    # Fichier synchronise
    audit_file(
        PROCESSED_DIR / "IWM_SPY.csv",
        ["IWM_", "SPY_"]
    )

    # Sauvegarder le rapport
    report = pd.DataFrame(results)

    report.to_csv(REPORT_FILE, index=False)

    print("\nControles termines.")
    print(f"Rapport : {REPORT_FILE}")

    print("\nResume des resultats :")

    print(
        report["status"]
        .value_counts()
        .to_string()
    )

    print("\nDetails des anomalies :")

    anomalies = report[
        report["status"].isin(["ERROR", "WARNING"])
    ]

    if anomalies.empty:
        print("Aucune anomalie detectee.")
    else:
        print(
            anomalies[
                ["file", "check", "status", "details"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()

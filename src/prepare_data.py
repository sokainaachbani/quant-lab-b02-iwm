
"""
D02 - Preparation des donnees
Projet : Quant Lab B02 - IWM

Synchronisation des donnees IWM et SPY
sur les dates de cotation communes.
"""

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. Chemins des fichiers
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDIT_DIR = PROJECT_ROOT / "reports" / "audit"

IWM_FILE = RAW_DIR / "IWM.csv"
SPY_FILE = RAW_DIR / "SPY.csv"

OUTPUT_FILE = PROCESSED_DIR / "IWM_SPY.csv"
ALIGNMENT_FILE = AUDIT_DIR / "date_alignment_report.csv"


# --------------------------------------------------
# 2. Chargement des donnees
# --------------------------------------------------

def load_data(file_path, ticker):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    df = pd.read_csv(file_path, parse_dates=["Date"])

    required_columns = [
        "Date", "Open", "High", "Low", "Close", "Volume"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans {ticker} : {missing}"
        )

    df = df[required_columns].copy()

    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

    if df["Date"].duplicated().any():
        raise ValueError(
            f"Dates dupliquees dans le fichier {ticker}."
        )

    df = df.set_index("Date").sort_index()

    # Ajouter le nom de l'instrument aux colonnes
    df = df.add_prefix(f"{ticker}_")

    return df


# --------------------------------------------------
# 3. Synchronisation des dates
# --------------------------------------------------

def prepare_data():

    print("Chargement des donnees IWM et SPY...")

    iwm = load_data(IWM_FILE, "IWM")
    spy = load_data(SPY_FILE, "SPY")

    # Rapport des dates presentes dans chaque fichier
    date_audit = pd.DataFrame(index=iwm.index.union(spy.index))
    date_audit.index.name = "Date"

    date_audit["present_IWM"] = date_audit.index.isin(iwm.index)
    date_audit["present_SPY"] = date_audit.index.isin(spy.index)

    date_audit = date_audit.reset_index()

    date_audit["date_status"] = "common"
    date_audit.loc[
        date_audit["present_IWM"] & ~date_audit["present_SPY"],
        "date_status"
    ] = "IWM_only"

    date_audit.loc[
        ~date_audit["present_IWM"] & date_audit["present_SPY"],
        "date_status"
    ] = "SPY_only"

    # Sauvegarder le rapport des dates
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    date_audit.to_csv(ALIGNMENT_FILE, index=False)

    # Garder uniquement les dates communes
    synchronized = iwm.join(
        spy,
        how="inner",
        validate="one_to_one"
    )

    if synchronized.empty:
        raise ValueError(
            "Aucune date commune entre IWM et SPY."
        )

    synchronized = synchronized.sort_index()

    # Vérifier les dates et les doublons
    if synchronized.index.has_duplicates:
        raise ValueError(
            "Des dates dupliquees existent apres synchronisation."
        )

    # Sauvegarder les donnees preparees
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    synchronized.to_csv(
        OUTPUT_FILE,
        index_label="Date"
    )

    # --------------------------------------------------
    # 4. Resume
    # --------------------------------------------------

    common_count = len(synchronized)
    iwm_only = int((date_audit["date_status"] == "IWM_only").sum())
    spy_only = int((date_audit["date_status"] == "SPY_only").sum())

    print("\nSynchronisation terminee.")
    print(f"Dates communes : {common_count}")
    print(f"Dates presentes uniquement dans IWM : {iwm_only}")
    print(f"Dates presentes uniquement dans SPY : {spy_only}")

    print(f"\nFichier prepare : {OUTPUT_FILE}")
    print(f"Rapport des dates : {ALIGNMENT_FILE}")


# --------------------------------------------------
# 5. Point d'entree
# --------------------------------------------------

if __name__ == "__main__":
    prepare_data()

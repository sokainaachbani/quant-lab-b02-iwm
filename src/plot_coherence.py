
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_DIR / "data" / "processed" / "IWM_SPY.csv"
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"
OUTPUT_FILE = OUTPUT_DIR / "price_coherence.png"


def main():
    # Vérifier l'existence du fichier de données
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Fichier introuvable : {DATA_FILE}")

    # Charger les données synchronisées
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    required_columns = ["Date", "IWM_Close", "SPY_Close"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Colonne manquante : {column}")

    # Vérifier et préparer les données
    df = df[required_columns].copy()
    df = df.sort_values("Date")

    if df[required_columns].isnull().any().any():
        raise ValueError("Des valeurs manquantes sont présentes.")

    if (df[["IWM_Close", "SPY_Close"]] <= 0).any().any():
        raise ValueError("Les prix de clôture doivent être positifs.")

    if df["Date"].duplicated().any():
        raise ValueError("Des dates dupliquées sont présentes.")

    # Indexation des deux séries à une base de 100
    df["IWM_Index"] = df["IWM_Close"] / df["IWM_Close"].iloc[0] * 100
    df["SPY_Index"] = df["SPY_Close"] / df["SPY_Close"].iloc[0] * 100

    # Créer le dossier de sortie
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Générer le graphique
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["Date"],
        df["IWM_Index"],
        label="IWM - Small Caps",
        linewidth=1.2
    )

    plt.plot(
        df["Date"],
        df["SPY_Index"],
        label="SPY - Benchmark",
        linewidth=1.2
    )

    plt.title("Comparaison de l'évolution de IWM et SPY (base 100)")
    plt.xlabel("Date")
    plt.ylabel("Indice de clôture (base 100)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Sauvegarder le graphique
    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close()

    print("Graphique genere avec succes.")
    print(f"Periode : {df['Date'].min().date()} au {df['Date'].max().date()}")
    print(f"Nombre de dates : {len(df)}")
    print(f"Fichier sauvegarde : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

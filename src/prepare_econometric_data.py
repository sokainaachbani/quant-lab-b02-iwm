
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "IWM_SPY.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "IWM_SPY_returns.csv"

# 2. Charger les données
df = pd.read_csv(INPUT_FILE)

# Nettoyer les noms de colonnes
df.columns = df.columns.str.strip().str.replace("*", "", regex=False)

# 3. Vérifier les colonnes nécessaires
required_columns = ["Date", "IWM_Close", "SPY_Close"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes : {missing_columns}"
    )

# 4. Préparer les dates
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

if df["Date"].isna().any():
    raise ValueError("Certaines dates sont invalides.")

if df["Date"].duplicated().any():
    raise ValueError("Des dates sont dupliquées.")

df = df.sort_values("Date").reset_index(drop=True)

# 5. Vérifier les prix
for col in ["IWM_Close", "SPY_Close"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[col].isna().any():
        raise ValueError(f"Valeurs manquantes dans {col}.")

    if (df[col] <= 0).any():
        raise ValueError(f"Prix non positifs dans {col}.")

# 6. Calculer les rendements logarithmiques
df["IWM_Return"] = np.log(
    df["IWM_Close"] / df["IWM_Close"].shift(1)
)

df["SPY_Return"] = np.log(
    df["SPY_Close"] / df["SPY_Close"].shift(1)
)

# 7. Créer la variable SPY retardée
df["SPY_Return_lag1"] = df["SPY_Return"].shift(1)

# 8. Supprimer les premières lignes sans rendements disponibles
df = df.dropna(
    subset=["IWM_Return", "SPY_Return", "SPY_Return_lag1"]
).reset_index(drop=True)

# 9. Sauvegarder les données préparées
df.to_csv(OUTPUT_FILE, index=False)

# 10. Afficher le bilan
print("======================================")
print("PREPARATION ECONOMETRIQUE TERMINEE")
print("======================================")

print(f"Nombre d'observations : {len(df)}")
print(f"Premiere date : {df['Date'].min().date()}")
print(f"Derniere date : {df['Date'].max().date()}")

print("\nColonnes ajoutees :")
print("- IWM_Return")
print("- SPY_Return")
print("- SPY_Return_lag1")

print(f"\nFichier sauvegarde : {OUTPUT_FILE}")

print("\nApercu des donnees :")
print(
    df[[
        "Date",
        "IWM_Close",
        "SPY_Close",
        "IWM_Return",
        "SPY_Return",
        "SPY_Return_lag1"
    ]].head()
)

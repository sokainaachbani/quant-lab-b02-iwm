
import pandas as pd
from pathlib import Path

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "IWM_SPY_returns.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "econometric_splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Charger les données préparées
df = pd.read_csv(INPUT_FILE)

# 3. Vérifier les colonnes nécessaires
required_columns = [
    "Date",
    "IWM_Return",
    "SPY_Return",
    "SPY_Return_lag1"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Colonnes manquantes : {missing}")

# 4. Préparer et vérifier les dates
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

if df["Date"].isna().any():
    raise ValueError("Dates invalides détectées.")

if df["Date"].duplicated().any():
    raise ValueError("Dates dupliquées détectées.")

df = df.sort_values("Date").reset_index(drop=True)

# 5. Définir les périodes
train = df[
    (df["Date"] >= "2018-01-01") &
    (df["Date"] <= "2022-12-31")
].copy()

validation = df[
    (df["Date"] >= "2023-01-01") &
    (df["Date"] <= "2024-12-31")
].copy()

test = df[
    (df["Date"] >= "2025-01-01") &
    (df["Date"] <= "2026-10-30")
].copy()

# 6. Vérifier que les trois ensembles ne sont pas vides
if train.empty or validation.empty or test.empty:
    raise ValueError(
        "Un ensemble est vide. Vérifiez les dates disponibles "
        "dans IWM_SPY_returns.csv."
    )

# 7. Vérifier l'absence de chevauchement des périodes
assert train["Date"].max() < validation["Date"].min()
assert validation["Date"].max() < test["Date"].min()

# 8. Sauvegarder les trois ensembles
train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)

# 9. Afficher le bilan
print("======================================")
print("DECOUPAGE CHRONOLOGIQUE TERMINE")
print("======================================")

for name, data in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(f"\n{name}")
    print(f"Nombre de lignes : {len(data)}")
    print(f"Première date : {data['Date'].min().date()}")
    print(f"Dernière date : {data['Date'].max().date()}")

print("\nFichiers sauvegardés dans :", OUTPUT_DIR)
print("\nAucun chevauchement entre les trois périodes.")

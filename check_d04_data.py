
import pandas as pd
from pathlib import Path

files = [
    "data/processed/econometric_splits/train.csv",
    "data/processed/econometric_splits/validation.csv",
    "data/processed/econometric_splits/test.csv"
]

for file in files:
    df = pd.read_csv(file)

    print("\n===================================")
    print("FICHIER :", Path(file).name)
    print("===================================")

    print("Dimensions :", df.shape)
    print("Colonnes :", df.columns.tolist())
    print("\nPremières lignes :")
    print(df.head(3).to_string(index=False))

    if "Date" in df.columns:
        print("\nPremière date :", df["Date"].min())
        print("Dernière date :", df["Date"].max())

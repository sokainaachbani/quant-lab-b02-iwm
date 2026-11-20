
import pandas as pd
from pathlib import Path
from models.baseline import generate_baseline

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "econometric_splits"

OUTPUT_DIR = BASE_DIR / "reports" / "econometrics" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Charger les données
train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Date"])
validation = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["Date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Date"])

# 3. Vérifier les données
for name, df in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    if df.empty:
        raise ValueError(f"Le fichier {name} est vide.")

    if df["IWM_Return"].isna().any():
        raise ValueError(f"Valeurs manquantes dans {name}.")

    if not df["Date"].is_monotonic_increasing:
        raise ValueError(f"Dates non chronologiques dans {name}.")

# 4. Générer les prévisions de validation
validation_forecasts = generate_baseline(
    train,
    validation,
    "Validation"
)

# 5. Préparer l'historique disponible avant le test
history_for_test = pd.concat(
    [train, validation],
    ignore_index=True
)

# 6. Générer les prévisions du test
test_forecasts = generate_baseline(
    history_for_test,
    test,
    "Test"
)

# 7. Sauvegarder les résultats
validation_forecasts.to_csv(
    OUTPUT_DIR / "baseline_validation.csv",
    index=False
)

test_forecasts.to_csv(
    OUTPUT_DIR / "baseline_test.csv",
    index=False
)

# 8. Afficher le bilan
print("======================================")
print("BASELINE : EXECUTION TERMINEE")
print("======================================")

print("\nValidation :", len(validation_forecasts), "observations")
print("Test :", len(test_forecasts), "observations")

print("\nModeles generes :")
print("- Naive")
print("- Historical Mean")
print("- Moving Average (20)")

print("\nFichiers sauvegardes :")
print(OUTPUT_DIR / "baseline_validation.csv")
print(OUTPUT_DIR / "baseline_test.csv")

print("\nPrevisions chronologiques sans fuite temporelle.")

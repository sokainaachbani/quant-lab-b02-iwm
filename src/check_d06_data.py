from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# D06 - Verification des donnees du backtest
# B02 - IWM
# ============================================================

# Racine du projet
ROOT = Path(__file__).resolve().parents[1]

# Chemins des fichiers de validation
RISK_PATH = (
    ROOT / "reports" / "risk_ml"
    / "B02_RF_GARCH_validation.csv"
)

PRICE_PATH = (
    ROOT / "data" / "processed"
    / "econometric_splits" / "validation.csv"
)


# ============================================================
# 1. Chargement des donnees
# ============================================================

df_risk = pd.read_csv(RISK_PATH)
df_prices = pd.read_csv(PRICE_PATH)

print("=" * 60)
print("1. DIMENSIONS DES DONNEES")
print("=" * 60)

print("Donnees de risque :", df_risk.shape)
print("Donnees de prix   :", df_prices.shape)


# ============================================================
# 2. Verification des colonnes
# ============================================================

print("\n2. COLONNES DISPONIBLES")

print("\nColonnes du fichier de risque :")
print(df_risk.columns.tolist())

print("\nColonnes du fichier des prix :")
print(df_prices.columns.tolist())

risk_columns = [
    "Date", "Target_Date", "Prevision", "Sigma",
    "VaR_95", "VaR_99", "ES_95", "ES_99",
    "IWM_Vol_20", "Regime"
]

price_columns = [
    "Date", "IWM_Open", "IWM_Close"
]

missing_risk = set(risk_columns) - set(df_risk.columns)
missing_prices = set(price_columns) - set(df_prices.columns)

if missing_risk or missing_prices:
    raise ValueError(
        f"Colonnes absentes : {missing_risk}, {missing_prices}"
    )


# ============================================================
# 3. Conversion des dates
# ============================================================

df_risk["Date"] = pd.to_datetime(df_risk["Date"])
df_risk["Target_Date"] = pd.to_datetime(df_risk["Target_Date"])

df_prices["Date"] = pd.to_datetime(df_prices["Date"])


# ============================================================
# 4. Apercu des donnees
# ============================================================

print("\n3. APERCU DES PREVISIONS")

print(df_risk.head().to_string(index=False))

print("\n4. APERCU DES PRIX")

print(
    df_prices[price_columns].head().to_string(index=False)
)


# ============================================================
# 5. Verification des periodes
# ============================================================

print("\n5. PERIODES")

print("Premiere decision :", df_risk["Date"].min())
print("Derniere decision :", df_risk["Date"].max())

print("Premiere execution :", df_risk["Target_Date"].min())
print("Derniere execution :", df_risk["Target_Date"].max())

print("Premier prix :", df_prices["Date"].min())
print("Dernier prix :", df_prices["Date"].max())


# ============================================================
# 6. Valeurs manquantes
# ============================================================

print("\n6. VALEURS MANQUANTES")

print("\nDonnees de risque :")
print(df_risk[risk_columns].isna().sum())

print("\nDonnees de prix :")
print(df_prices[price_columns].isna().sum())


# ============================================================
# 7. Verification des doublons
# ============================================================

print("\n7. DOUBLONS")

print(
    "Dates de decision dupliquees :",
    df_risk["Date"].duplicated().sum()
)

print(
    "Dates d'execution dupliquees :",
    df_risk["Target_Date"].duplicated().sum()
)

print(
    "Dates de prix dupliquees :",
    df_prices["Date"].duplicated().sum()
)


# ============================================================
# 8. Verification des regimes de volatilite
# ============================================================

print("\n8. REGIMES DE VOLATILITE")

print(df_risk["Regime"].value_counts(dropna=False))

print("\nPourcentages :")

print(
    (df_risk["Regime"].value_counts(normalize=True) * 100)
    .round(2)
)


# ============================================================
# 9. Statistiques descriptives
# ============================================================

print("\n9. STATISTIQUES DESCRIPTIVES")

numeric_columns = [
    "Prevision", "Sigma", "VaR_95", "VaR_99",
    "ES_95", "ES_99", "IWM_Vol_20"
]

print(
    df_risk[numeric_columns]
    .describe()
    .round(6)
    .to_string()
)


# ============================================================
# 10. Verification des valeurs numeriques
# ============================================================

print("\n10. CONTROLE DES VALEURS")

print(
    "Sigma nul ou negatif :",
    (df_risk["Sigma"] <= 0).sum()
)

print(
    "Prix d'ouverture nul ou negatif :",
    (df_prices["IWM_Open"] <= 0).sum()
)

print(
    "Prix de cloture nul ou negatif :",
    (df_prices["IWM_Close"] <= 0).sum()
)

print(
    "Valeurs infinies dans les previsions :",
    np.isinf(df_risk[numeric_columns]).sum().sum()
)

print(
    "Valeurs infinies dans les prix :",
    np.isinf(
        df_prices[["IWM_Open", "IWM_Close"]]
    ).sum().sum()
)


# ============================================================
# 11. Verification du calendrier
# ============================================================

print("\n11. CONTROLE DU CALENDRIER")

print(
    "Dates de decision triees :",
    df_risk["Date"].is_monotonic_increasing
)

print(
    "Dates des prix triees :",
    df_prices["Date"].is_monotonic_increasing
)

invalid_dates = (
    df_risk["Target_Date"] <= df_risk["Date"]
).sum()

print(
    "Dates d'execution incorrectes :",
    invalid_dates
)

missing_execution = (
    ~df_risk["Target_Date"].isin(df_prices["Date"])
).sum()

print(
    "Dates d'execution sans prix :",
    missing_execution
)

missing_decision = (
    ~df_risk["Date"].isin(df_prices["Date"])
).sum()

print(
    "Dates de decision sans prix :",
    missing_decision
)

# Verification de la seance suivante dans le fichier des prix
calendar = (
    df_prices["Date"]
    .dropna()
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

next_session = pd.Series(
    calendar.shift(-1).to_numpy(),
    index=calendar
)

expected_dates = df_risk["Date"].map(next_session)

incorrect_sessions = (
    expected_dates != df_risk["Target_Date"]
).sum()

print(
    "Target_Date differente de la seance suivante :",
    incorrect_sessions
)

print("\nFin des controles D06.")
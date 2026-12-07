
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Charger les données
# ==========================================

data = pd.read_csv(
    "data/processed/econometric_splits/validation.csv"
)

risk = pd.read_csv(
    "reports/risk/var_es_validation.csv"
)

# Vérifier les colonnes nécessaires
if "Date" not in data.columns or "IWM_Return" not in data.columns:
    raise ValueError("Colonnes Date ou IWM_Return manquantes dans validation.csv.")

required = ["Date", "VaR_95_Return", "VaR_99_Return"]

if not all(col in risk.columns for col in required):
    raise ValueError("Colonnes nécessaires manquantes dans var_es_validation.csv.")

# Vérifier le nombre de lignes
if len(data) != len(risk):
    raise ValueError("Les fichiers ne contiennent pas le même nombre de lignes.")

# Vérifier la correspondance des dates
dates_data = pd.to_datetime(data["Date"], errors="coerce")
dates_risk = pd.to_datetime(risk["Date"], errors="coerce")

if dates_data.isna().any() or dates_risk.isna().any():
    raise ValueError("Certaines dates sont invalides.")

if not dates_data.reset_index(drop=True).equals(
    dates_risk.reset_index(drop=True)
):
    raise ValueError("Les dates des deux fichiers ne correspondent pas.")

# Extraire les rendements réels
actual_returns = data["IWM_Return"].to_numpy(dtype=float)

if not np.isfinite(actual_returns).all():
    raise ValueError("Les rendements réels contiennent des valeurs invalides.")

# Une perte positive correspond à un rendement négatif
actual_losses = -actual_returns


# ==========================================
# 2. Vérifier et récupérer les VaR
# ==========================================

var95 = risk["VaR_95_Return"].to_numpy(dtype=float)
var99 = risk["VaR_99_Return"].to_numpy(dtype=float)

if not np.isfinite(np.column_stack([var95, var99])).all():
    raise ValueError("Les VaR contiennent des valeurs invalides.")

# Vérifier la cohérence des seuils de perte
if np.any(var95 < 0) or np.any(var99 < 0):
    raise ValueError("Les VaR doivent être exprimées comme des pertes positives.")

if np.any(var99 < var95):
    raise ValueError("La VaR à 99 % doit être supérieure ou égale à la VaR à 95 %.")


# ==========================================
# 3. Détecter les dépassements
# ==========================================

# Dépassement lorsque la perte réelle est strictement
# supérieure au seuil de perte prévu par la VaR.

breach95 = actual_losses > var95
breach99 = actual_losses > var99


# ==========================================
# 4. Calculer les statistiques
# ==========================================

n = len(actual_losses)

if n == 0:
    raise ValueError("Aucune observation disponible pour le backtesting.")

count95 = int(breach95.sum())
count99 = int(breach99.sum())

frequency95 = count95 / n
frequency99 = count99 / n

expected95 = 0.05
expected99 = 0.01

results = pd.DataFrame([
    {
        "Confidence_Level": "95%",
        "Observations": n,
        "Expected_Breach_Rate": expected95,
        "Expected_Breaches": n * expected95,
        "Actual_Breaches": count95,
        "Actual_Breach_Rate": frequency95,
        "Difference": frequency95 - expected95
    },
    {
        "Confidence_Level": "99%",
        "Observations": n,
        "Expected_Breach_Rate": expected99,
        "Expected_Breaches": n * expected99,
        "Actual_Breaches": count99,
        "Actual_Breach_Rate": frequency99,
        "Difference": frequency99 - expected99
    }
])


# ==========================================
# 5. Enregistrer les résultats
# ==========================================

output_dir = Path("reports/risk")
output_dir.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output_dir / "var_backtest_summary.csv",
    index=False
)

daily = pd.DataFrame({
    "Date": data["Date"],
    "Actual_Return": actual_returns,
    "Actual_Loss": actual_losses,
    "VaR_95": var95,
    "VaR_99": var99,
    "Breach_95": breach95,
    "Breach_99": breach99
})

daily.to_csv(
    output_dir / "var_backtest_daily.csv",
    index=False
)


# ==========================================
# 6. Afficher les résultats
# ==========================================

print("\n=== BACKTESTING VaR - VALIDATION ===")
print(results.to_string(index=False))

print("\nFichiers enregistrés :")
print(output_dir / "var_backtest_summary.csv")
print(output_dir / "var_backtest_daily.csv")

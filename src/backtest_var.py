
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

if len(data) != len(risk):
    raise ValueError("Les fichiers ne contiennent pas le même nombre de lignes.")

if not data["Date"].astype(str).equals(risk["Date"].astype(str)):
    raise ValueError("Les dates des deux fichiers ne correspondent pas.")

actual_returns = data["IWM_Return"].to_numpy(dtype=float)

if not np.isfinite(actual_returns).all():
    raise ValueError("Les rendements réels contiennent des valeurs invalides.")

# Une perte positive correspond à un rendement négatif.
actual_losses = -actual_returns


# ==========================================
# 2. Vérifier les colonnes VaR
# ==========================================

required = ["VaR_95_Return", "VaR_99_Return"]

if not all(col in risk.columns for col in required):
    raise ValueError("Colonnes VaR manquantes.")

var95 = risk["VaR_95_Return"].to_numpy(dtype=float)
var99 = risk["VaR_99_Return"].to_numpy(dtype=float)

if not np.isfinite(np.column_stack([var95, var99])).all():
    raise ValueError("Les VaR contiennent des valeurs invalides.")


# ==========================================
# 3. Détecter les dépassements
# ==========================================

# Un dépassement se produit lorsque la perte
# réelle dépasse strictement la VaR prévue.

breach95 = actual_losses > var95
breach99 = actual_losses > var99


# ==========================================
# 4. Calculer les statistiques
# ==========================================

n = len(actual_losses)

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

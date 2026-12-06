
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.risk import kupiec_pof_test

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RISK_DIR = ROOT_DIR / "reports" / "risk"

# ==========================================
# 1. Charger les données
# ==========================================

data = pd.read_csv(DATA_DIR / "validation.csv")

risk = pd.read_csv(RISK_DIR / "var_es_validation.csv")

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
# 4. Calculer les statistiques et test Kupiec POF
# ==========================================

summary_rows = []
for confidence, breaches in [(0.95, breach95), (0.99, breach99)]:
    kupiec = kupiec_pof_test(breaches, confidence_level=confidence)
    summary_rows.append({
        "Confidence_Level": f"{int(confidence * 100)}%",
        "Observations": kupiec["Observations"],
        "Expected_Breach_Rate": kupiec["Expected_Breach_Rate"],
        "Expected_Breaches": kupiec["Observations"] * kupiec["Expected_Breach_Rate"],
        "Actual_Breaches": kupiec["Actual_Breaches"],
        "Actual_Breach_Rate": kupiec["Actual_Breach_Rate"],
        "Difference": kupiec["Actual_Breach_Rate"] - kupiec["Expected_Breach_Rate"],
        "Kupiec_LR_Statistic": kupiec["Kupiec_LR_Statistic"],
        "Kupiec_p_value": kupiec["Kupiec_p_value"],
        "Kupiec_Decision": kupiec["Kupiec_Decision"]
    })

results = pd.DataFrame(summary_rows)


# ==========================================
# 5. Enregistrer les résultats
# ==========================================

output_dir = RISK_DIR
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

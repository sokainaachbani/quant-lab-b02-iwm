
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Chemins
INPUT_FILE = Path("reports/econometrics/results/final_test_forecasts.csv")
OUTPUT_FILE = Path("reports/econometrics/figures/final_test_predictions.png")

# Vérifier le fichier
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])

# Colonnes nécessaires
required_columns = [
    "Date",
    "Actual_Return",
    "Historical_Mean_Forecast",
      "ARIMA_0_0_1_Forecast",
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes : {missing_columns}\n"
        f"Colonnes disponibles : {list(df.columns)}"
    )

# Vérifications
if df.empty:
    raise ValueError("Le fichier des prévisions est vide.")

if df[required_columns].isna().any().any():
    raise ValueError("Des valeurs manquantes existent dans les colonnes utilisées.")

df = df.sort_values("Date")

# Graphique
plt.figure(figsize=(15, 7))

plt.plot(
    df["Date"],
    df["Actual_Return"],
    label="Rendements réels IWM",
    color="black",
    linewidth=0.8,
    alpha=0.65,
)

plt.plot(
    df["Date"],
    df["Historical_Mean_Forecast"],
    label="Historical Mean",
    linewidth=1.2,
)

plt.plot(
    df["Date"],
    df["ARIMA_0_0_1_Forecast"],
    label="ARIMA(0,0,1)",
    linewidth=1.2,
)

plt.axhline(0, linewidth=0.8, linestyle="--")

plt.title("Prévisions des rendements IWM — Période Test")
plt.xlabel("Date")
plt.ylabel("Rendement journalier")
plt.legend()
plt.grid(True, alpha=0.25)

plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=45)

plt.tight_layout()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.close()

print("SUCCES : graphique genere.")
print(f"Fichier : {OUTPUT_FILE.resolve()}")
print(f"Observations tracees : {len(df)}")

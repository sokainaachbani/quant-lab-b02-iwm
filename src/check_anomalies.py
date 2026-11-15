
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

files = {
    "IWM": ROOT / "data/raw/IWM.csv",
    "SPY": ROOT / "data/raw/SPY.csv"
}

for ticker, file_path in files.items():

    df = pd.read_csv(file_path, parse_dates=["Date"])
    df = df.sort_values("Date")

    df["Daily_Return"] = df["Close"].pct_change() * 100

    anomalies = df[df["Daily_Return"].abs() > 10]

    print(f"\n===== {ticker} =====")

    if anomalies.empty:
        print("Aucune variation superieure a 10 %.")
    else:
        print(
            anomalies[
                ["Date", "Close", "Daily_Return"]
            ].to_string(index=False)
        )


import pandas as pd
from pathlib import Path


# ==================================================
# 1. Chemins
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"

train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Date"])
validation = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["Date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Date"])

baseline = pd.read_csv(
    RESULTS_DIR / "baseline_validation.csv",
    parse_dates=["Date"]
)

arima = pd.read_csv(
    RESULTS_DIR / "arima_validation_forecasts.csv",
    parse_dates=["Date"]
)

sarima = pd.read_csv(
    RESULTS_DIR / "sarima_validation_forecasts.csv",
    parse_dates=["Date"]
)

sarimax = pd.read_csv(
    RESULTS_DIR / "sarimax_validation_forecasts.csv",
    parse_dates=["Date"]
)


# ==================================================
# 2. Vérification des périodes
# ==================================================

print("\n========== PERIODES DES DONNEES ==========")

for name, df in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(
        f"{name}: {df['Date'].min().date()} -> "
        f"{df['Date'].max().date()} ({len(df)} observations)"
    )

assert train["Date"].max() < validation["Date"].min(), (
    "Erreur : Train et Validation se chevauchent."
)

assert validation["Date"].max() < test["Date"].min(), (
    "Erreur : Validation et Test se chevauchent."
)

print("\nPASS : les trois périodes sont chronologiquement séparées.")


# ==================================================
# 3. Vérification des prévisions
# ==================================================

forecast_files = {
    "Baseline": baseline,
    "ARIMA": arima,
    "SARIMA": sarima,
    "SARIMAX": sarimax
}

expected_dates = validation["Date"].reset_index(drop=True)
expected_returns = validation["IWM_Return"].to_numpy(dtype=float)

report = []

for model_name, forecasts in forecast_files.items():

    forecasts = forecasts.copy()

    dates_sorted = forecasts["Date"].is_monotonic_increasing
    no_duplicates = not forecasts["Date"].duplicated().any()

    same_dates = (
        len(forecasts) == len(expected_dates)
        and forecasts["Date"].reset_index(drop=True).equals(expected_dates)
    )

    actual_matches = (
        len(forecasts) == len(expected_returns)
        and (
            abs(
                forecasts["Actual_Return"].to_numpy(dtype=float)
                - expected_returns
            ) < 1e-10
        ).all()
    )

    no_missing = not forecasts[
        ["Date", "Actual_Return"]
    ].isna().any().any()

    if model_name == "Baseline":
        prediction_columns = [
            "Naive_Forecast",
            "Historical_Mean_Forecast",
            "Moving_Average_Forecast"
        ]
    else:
        prediction_columns = ["Predicted_Return"]

    predictions_valid = (
        forecasts[prediction_columns]
        .apply(pd.to_numeric, errors="coerce")
        .notna()
        .all()
        .all()
    )

    checks = {
        "Dates_Chronological": dates_sorted,
        "No_Duplicate_Dates": no_duplicates,
        "Dates_Match_Validation": same_dates,
        "Actual_Returns_Match": actual_matches,
        "No_Missing_Values": no_missing,
        "Predictions_Valid": predictions_valid
    }

    status = all(checks.values())

    report.append({
        "Model": model_name,
        "Observations": len(forecasts),
        **checks,
        "Status": "PASS" if status else "FAIL"
    })

    print(f"\n{model_name} :")

    for check_name, result in checks.items():
        print(f"{check_name} : {'PASS' if result else 'FAIL'}")


# ==================================================
# 4. Enregistrement du rapport
# ==================================================

report_df = pd.DataFrame(report)

report_path = RESULTS_DIR / "forecast_integrity_report.csv"

report_df.to_csv(report_path, index=False)

print("\n========== RESULTAT FINAL ==========")

print(report_df.to_string(index=False))

if not (report_df["Status"] == "PASS").all():
    raise RuntimeError(
        "Certaines vérifications ont échoué. "
        "Ne pas passer à l'évaluation finale."
    )

print("\nSUCCES : toutes les prévisions de validation sont vérifiées.")
print("Rapport :", report_path)

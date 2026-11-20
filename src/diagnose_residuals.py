
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot


# ==================================================
# 1. Définition des chemins
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "econometrics" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Chargement des prévisions de validation
# ==================================================

baseline = pd.read_csv(
    RESULTS_DIR / "baseline_validation.csv"
)

arima = pd.read_csv(
    RESULTS_DIR / "arima_validation_forecasts.csv"
)
sarima = pd.read_csv(
    RESULTS_DIR / "sarima_validation_forecasts.csv"
)

sarimax = pd.read_csv(
    RESULTS_DIR / "sarimax_validation_forecasts.csv"
)
baseline["Date"] = pd.to_datetime(baseline["Date"])
arima["Date"] = pd.to_datetime(arima["Date"])
sarima["Date"] = pd.to_datetime(sarima["Date"])
sarimax["Date"] = pd.to_datetime(sarimax["Date"])
# Historical Mean
historical_mean_residuals = (
    baseline["Actual_Return"].to_numpy(dtype=float)
    - baseline["Historical_Mean_Forecast"].to_numpy(dtype=float)
)

# ARIMA(0,0,1), meilleur ARIMA selon le RMSE
arima_residuals = (
    arima["Actual_Return"].to_numpy(dtype=float)
    - arima["Predicted_Return"].to_numpy(dtype=float)
)
# SARIMA
sarima_residuals = (
    sarima["Actual_Return"].to_numpy(dtype=float)
    - sarima["Predicted_Return"].to_numpy(dtype=float)
)

# SARIMAX
sarimax_residuals = (
    sarimax["Actual_Return"].to_numpy(dtype=float)
    - sarimax["Predicted_Return"].to_numpy(dtype=float)
)
naive_residuals = (
    baseline["Actual_Return"].to_numpy(dtype=float)
    - baseline["Naive_Forecast"].to_numpy(dtype=float)
)
# ==================================================
# 3. Fonction de diagnostic
# ==================================================

def diagnose_model(model_name, dates, residuals):

    residuals = np.asarray(residuals, dtype=float)

    if not np.isfinite(residuals).all():
        raise ValueError(
            f"Les résidus du modèle {model_name} contiennent "
            "des valeurs manquantes ou invalides."
        )

    # Test de Ljung-Box
    ljung_box = acorr_ljungbox(
        residuals,
        lags=[10],
        return_df=True
    )

    # Test de Jarque-Bera
    jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
        residuals
    )

    # Test ARCH-LM
    arch_stat, arch_pvalue, _, _ = het_arch(
        residuals,
        nlags=10
    )

    results = {
        "Model": model_name,
        "Observations": len(residuals),
        "Mean_Residual": np.mean(residuals),
        "Std_Residual": np.std(residuals, ddof=1),
        "Ljung_Box_Statistic": ljung_box["lb_stat"].iloc[0],
        "Ljung_Box_p_value": ljung_box["lb_pvalue"].iloc[0],
        "Jarque_Bera_Statistic": jb_stat,
        "Jarque_Bera_p_value": jb_pvalue,
        "ARCH_LM_Statistic": arch_stat,
        "ARCH_LM_p_value": arch_pvalue
    }

    # ==================================================
    # 4. Graphiques des résidus
    # ==================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Résidus dans le temps
    axes[0, 0].plot(dates, residuals)
    axes[0, 0].axhline(0, linestyle="--")
    axes[0, 0].set_title("Résidus dans le temps")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Résidu")

    # Distribution des résidus
    axes[0, 1].hist(
        residuals,
        bins=30,
        edgecolor="black"
    )
    axes[0, 1].set_title("Distribution des résidus")
    axes[0, 1].set_xlabel("Résidu")
    axes[0, 1].set_ylabel("Fréquence")

    # Autocorrélation des résidus
    plot_acf(
        residuals,
        lags=30,
        ax=axes[1, 0]
    )
    axes[1, 0].set_title("Fonction d'autocorrélation (ACF)")

    # Graphique Q-Q
    qqplot(
        residuals,
        line="s",
        ax=axes[1, 1]
    )
    axes[1, 1].set_title("Graphique Q-Q")

    fig.suptitle(
        f"Diagnostic des résidus - {model_name}",
        fontsize=14
    )

    fig.tight_layout()

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
    )

    figure_path = FIGURES_DIR / f"residual_diagnostics_{safe_name}.png"

    fig.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nDiagnostic terminé : {model_name}")
    print("Ljung-Box p-value :", round(results["Ljung_Box_p_value"], 6))
    print("Jarque-Bera p-value :", round(results["Jarque_Bera_p_value"], 6))
    print("ARCH-LM p-value :", round(results["ARCH_LM_p_value"], 6))
    print("Graphique :", figure_path)

    return results


# ==================================================
# 5. Diagnostic des deux modèles
# ==================================================

diagnostic_results = []

diagnostic_results.append(
    diagnose_model(
        "Historical Mean",
        baseline["Date"],
        historical_mean_residuals
    )
)

diagnostic_results.append(
    diagnose_model(
        "ARIMA(0,0,1)",
        arima["Date"],
        arima_residuals
    )
)
diagnostic_results.append(
    diagnose_model(
        sarima["Model"].iloc[0],
        sarima["Date"],
        sarima_residuals
    )
)

diagnostic_results.append(
    diagnose_model(
        sarimax["Model"].iloc[0],
        sarimax["Date"],
        sarimax_residuals
    )
)
diagnostic_results.append(
    diagnose_model(
        "Naive",
        baseline["Date"],
        naive_residuals
    )
)
# ==================================================
# 6. Enregistrement des résultats
# ==================================================

diagnostic_df = pd.DataFrame(diagnostic_results)

diagnostic_path = RESULTS_DIR / "residual_tests.csv"

diagnostic_df.to_csv(
    diagnostic_path,
    index=False
)

print("\n========================================")
print("DIAGNOSTICS DES RESIDUS TERMINES")
print("========================================")

print(diagnostic_df.to_string(index=False))

print("\nFichier généré :")
print(diagnostic_path)

"""
D03 - Analyse de stationnarité (ADF) et fonctions ACF / PACF
Projet : Quant Lab B02 - IWM

Objectif :
- Vérifier la stationnarité des prix et des rendements sur l'ensemble Train
  uniquement (2018-2022) via le test Augmented Dickey-Fuller (ADF), afin de
  justifier statistiquement l'ordre de différenciation d = 0.
- Calculer et tracer les fonctions d'autocorrélation (ACF) et
  d'autocorrélation partielle (PACF) des rendements IWM sur Train afin
  d'identifier les ordres candidats (p, q) et une éventuelle saisonnalité.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ==================================================
# 1. Définition des chemins et paramètres
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"
RESULTS_DIR = ROOT_DIR / "reports" / "econometrics" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "econometrics" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MAX_LAGS = 30
SIGNIFICANCE_ALPHA = 0.05


# ==================================================
# 2. Fonctions d'analyse économétrique
# ==================================================

def run_adf_test(series: pd.Series, series_name: str, regression: str = "c") -> dict:
    """
    Exécute le test Augmented Dickey-Fuller (ADF).

    H0 : présence d'une racine unitaire (série non stationnaire).
    H1 : série stationnaire.
    """
    clean_series = pd.Series(series).dropna().to_numpy(dtype=float)

    if len(clean_series) < 20:
        raise ValueError(f"Série trop courte pour le test ADF : {series_name}")

    adf_stat, p_value, used_lag, n_obs, crit_values, _ = adfuller(
        clean_series,
        regression=regression,
        autolag="AIC",
        result_object=False
    )

    is_stationary = bool(p_value < SIGNIFICANCE_ALPHA)

    return {
        "Series": series_name,
        "Regression_Type": regression,
        "Observations": int(n_obs),
        "Used_Lags": int(used_lag),
        "ADF_Statistic": float(adf_stat),
        "p_value": float(p_value),
        "Critical_Value_1pct": float(crit_values["1%"]),
        "Critical_Value_5pct": float(crit_values["5%"]),
        "Critical_Value_10pct": float(crit_values["10%"]),
        "Stationary_5pct": is_stationary,
        "Conclusion": (
            "Stationnaire (rejet de H0 au seuil de 5 %)"
            if is_stationary
            else "Non stationnaire (H0 non rejetée au seuil de 5 %)"
        )
    }


def compute_acf_pacf_table(series: pd.Series, nlags: int = MAX_LAGS) -> pd.DataFrame:
    """
    Calcule les coefficients ACF et PACF et identifie les retards significatifs
    selon la borne asymptotique +/- 1.96 / sqrt(N).
    """
    clean_series = pd.Series(series).dropna().to_numpy(dtype=float)
    n = len(clean_series)
    conf_bound = 1.96 / np.sqrt(n)

    acf_vals = acf(clean_series, nlags=nlags, fft=False)
    pacf_vals = pacf(clean_series, nlags=nlags, method="ywm")

    rows = []
    for lag in range(1, nlags + 1):
        acf_val = float(acf_vals[lag])
        pacf_val = float(pacf_vals[lag])
        rows.append({
            "Lag": lag,
            "ACF": acf_val,
            "PACF": pacf_val,
            "Conf_Bound_95": float(conf_bound),
            "ACF_Significant": bool(abs(acf_val) > conf_bound),
            "PACF_Significant": bool(abs(pacf_val) > conf_bound),
        })

    return pd.DataFrame(rows)


def plot_acf_pacf_figure(series: pd.Series, nlags: int, output_path: Path) -> None:
    """
    Génère et sauvegarde la figure double panneau ACF / PACF sur Train.
    """
    clean_series = pd.Series(series).dropna().to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    plot_acf(clean_series, lags=nlags, ax=axes[0], zero=False)
    axes[0].set_title(
        "Fonction d'autocorrélation (ACF) — Rendements journaliers IWM (Train 2018–2022)"
    )
    axes[0].set_xlabel("Retard (séances)")
    axes[0].set_ylabel("ACF")
    axes[0].grid(True, alpha=0.3)

    plot_pacf(clean_series, lags=nlags, ax=axes[1], method="ywm", zero=False)
    axes[1].set_title(
        "Fonction d'autocorrélation partielle (PACF) — Rendements journaliers IWM (Train 2018–2022)"
    )
    axes[1].set_xlabel("Retard (séances)")
    axes[1].set_ylabel("PACF")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==================================================
# 3. Exécution principale (Train uniquement)
# ==================================================

def main():
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Fichier Train introuvable : {train_path}")

    train = pd.read_csv(train_path, parse_dates=["Date"])
    train = train.sort_values("Date").reset_index(drop=True)

    required_cols = ["IWM_Close", "SPY_Close", "IWM_Return", "SPY_Return"]
    missing = [col for col in required_cols if col not in train.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans train.csv : {missing}")

    # A. Tests ADF sur prix (niveaux) et rendements (Train uniquement)
    adf_specs = [
        ("IWM_Close", train["IWM_Close"], "c"),
        ("IWM_Close", train["IWM_Close"], "ct"),
        ("SPY_Close", train["SPY_Close"], "c"),
        ("SPY_Close", train["SPY_Close"], "ct"),
        ("IWM_Return", train["IWM_Return"], "c"),
        ("IWM_Return", train["IWM_Return"], "ct"),
        ("SPY_Return", train["SPY_Return"], "c"),
        ("SPY_Return", train["SPY_Return"], "ct"),
    ]

    adf_results = [
        run_adf_test(series, name, regression=reg)
        for name, series, reg in adf_specs
    ]
    adf_df = pd.DataFrame(adf_results)

    adf_path = RESULTS_DIR / "adf_stationarity_tests.csv"
    adf_df.to_csv(adf_path, index=False)

    # B. Calcul ACF / PACF sur IWM_Return (Train uniquement)
    acf_pacf_df = compute_acf_pacf_table(train["IWM_Return"], nlags=MAX_LAGS)
    acf_pacf_path = RESULTS_DIR / "acf_pacf_iwm_train.csv"
    acf_pacf_df.to_csv(acf_pacf_path, index=False)

    # C. Figure ACF / PACF
    figure_path = FIGURES_DIR / "acf_pacf_iwm_train.png"
    plot_acf_pacf_figure(train["IWM_Return"], nlags=MAX_LAGS, output_path=figure_path)

    # D. Affichage synthétique
    print("============================================================")
    print("TESTS DE STATIONNARITE ADF (TRAIN 2018-2022 UNIQUEMENT)")
    print("============================================================")
    print(
        adf_df[
            [
                "Series",
                "Regression_Type",
                "Used_Lags",
                "ADF_Statistic",
                "p_value",
                "Stationary_5pct",
            ]
        ].to_string(index=False)
    )

    sig_acf = acf_pacf_df.loc[acf_pacf_df["ACF_Significant"], "Lag"].tolist()
    sig_pacf = acf_pacf_df.loc[acf_pacf_df["PACF_Significant"], "Lag"].tolist()

    print("\n============================================================")
    print("ANALYSE ACF / PACF - IWM_Return (TRAIN UNIQUEMENT)")
    print("============================================================")
    print(f"Observations Train       : {len(train)}")
    print(f"Borne de confiance 95 %  : +/- {acf_pacf_df['Conf_Bound_95'].iloc[0]:.4f}")
    print(f"Retards ACF significatifs  (1..{MAX_LAGS}) : {sig_acf}")
    print(f"Retards PACF significatifs (1..{MAX_LAGS}) : {sig_pacf}")
    print("\nPremiers retards (1..10) :")
    print(
        acf_pacf_df.head(10)[
            ["Lag", "ACF", "PACF", "ACF_Significant", "PACF_Significant"]
        ].to_string(index=False)
    )

    print("\nFichiers générés :")
    print(f"- {adf_path}")
    print(f"- {acf_pacf_path}")
    print(f"- {figure_path}")


if __name__ == "__main__":
    main()

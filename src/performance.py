import numpy as np
import pandas as pd

from src.backtest import OUTPUT
from src.strategy import INITIAL_CAPITAL, TRADING_DAYS


# ============================================================
# D06 - Evaluation des performances financieres
# B02 - IWM
# ============================================================

FILES = {
    "RF + GARCH": "journal_validation.csv",
    "Buy & Hold": "buy_and_hold_validation.csv",
    "Cash": "cash_validation.csv"
}


# ============================================================
# 1. Calcul de la VaR et de l'Expected Shortfall historiques
# ============================================================

def historical_risk(returns, level):
    """
    Calcul de la VaR et de l'ES historiques.

    Les pertes sont exprimees avec un signe positif.
    """

    losses = -np.asarray(returns, dtype=float)

    alpha = 1 - level

    # Value at Risk historique
    var = np.quantile(
        losses,
        level,
        method="inverted_cdf"
    )

    # Expected Shortfall historique
    # Prise en compte des valeurs identiques au seuil
    es = var + (
        np.maximum(losses - var, 0).mean()
        / alpha
    )

    return var, es


# ============================================================
# 2. Calcul des indicateurs de performance
# ============================================================

def compute_metrics(df):
    """
    Calcule les indicateurs financiers
    a partir des rendements nets du portefeuille.
    """

    # Rendements journaliers nets
    r = df["Net_Return"].to_numpy(dtype=float)

    n = len(r)

    # Verification des rendements
    if (
        n == 0
        or not np.isfinite(r).all()
        or (r <= -1).any()
    ):
        raise ValueError("Rendements absents ou invalides.")

    # --------------------------------------------------------
    # A. Courbe de capital normalisee
    # --------------------------------------------------------

    curve = np.r_[1.0, np.cumprod(1 + r)]

    # --------------------------------------------------------
    # B. Rendement cumule
    # --------------------------------------------------------

    cumulative_return = curve[-1] - 1

    # --------------------------------------------------------
    # C. Rendement annualise
    # --------------------------------------------------------

    annualized_return = (
        curve[-1] ** (TRADING_DAYS / n) - 1
    )

    # --------------------------------------------------------
    # D. Volatilite annualisee
    # --------------------------------------------------------

    daily_volatility = (
        r.std(ddof=1) if n > 1 else np.nan
    )

    annualized_volatility = (
        daily_volatility * np.sqrt(TRADING_DAYS)
    )

    # --------------------------------------------------------
    # E. Ratio de Sharpe
    # Hypothese : taux sans risque nul
    # --------------------------------------------------------

    if daily_volatility > 0:

        sharpe_ratio = (
            r.mean()
            / daily_volatility
            * np.sqrt(TRADING_DAYS)
        )

    else:
        sharpe_ratio = np.nan

    # --------------------------------------------------------
    # F. Drawdown maximal
    # --------------------------------------------------------

    running_max = np.maximum.accumulate(curve)

    drawdown = curve / running_max - 1

    max_drawdown = drawdown.min()

    # --------------------------------------------------------
    # G. Perte extreme
    # --------------------------------------------------------

    worst_day = r.min()

    # --------------------------------------------------------
    # H. Nombre de transactions
    # --------------------------------------------------------

    transactions = (df["Quantity"] != 0).sum()

    # --------------------------------------------------------
    # I. Tableau des indicateurs
    # --------------------------------------------------------

    result = {

        "Sessions": n,

        "Cumulative_Return_Pct":
            cumulative_return * 100,

        "Annualized_Return_Pct":
            annualized_return * 100,

        "Annualized_Volatility_Pct":
            annualized_volatility * 100,

        "Sharpe": sharpe_ratio,

        "Max_Drawdown_Pct":
            max_drawdown * 100,

        "Worst_Day_Return_Pct":
            worst_day * 100,

        "Net_Profit_USD":
            df["Net_PnL"].sum(),

        "Transactions":
            transactions,

        "Fees_USD":
            df["Fees"].sum(),

        "Slippage_USD":
            df["Slippage"].sum(),

        "Total_Cost_USD":
            df["Total_Cost"].sum(),

        "Turnover":
            df["Turnover"].sum(),

        "Avg_Daily_Turnover_Pct":
            df["Turnover"].mean() * 100,

        "Avg_Exposure_Pct":
            df["Exposure_Open"].mean() * 100
    }

    # --------------------------------------------------------
    # J. VaR et Expected Shortfall
    # --------------------------------------------------------

    for level in (95, 99):

        var, es = historical_risk(
            r,
            level / 100
        )

        result[f"VaR_{level}_Pct"] = var * 100

        result[f"ES_{level}_Pct"] = es * 100

    return result


# ============================================================
# 3. Evaluation globale et stabilite temporelle
# ============================================================

def main():

    results = []
    yearly = []

    calendar = None

    for name, filename in FILES.items():

        # Chargement du journal
        df = pd.read_csv(
            OUTPUT / filename,
            parse_dates=["Target_Date"]
        )

        dates = df["Target_Date"]

        # Verification du calendrier
        if (
            len(df) != 501
            or not dates.is_unique
            or not dates.is_monotonic_increasing
        ):
            raise ValueError(
                f"Calendrier incorrect pour {name}"
            )

        # Verification des memes dates
        if calendar is None:

            calendar = dates

        elif not dates.equals(calendar):

            raise ValueError(
                f"Dates differentes pour {name}"
            )

        # Reconstruction du capital a partir
        # des rendements nets

        capital = INITIAL_CAPITAL * (
            1 + df["Net_Return"]
        ).cumprod()

        if not np.allclose(
            capital,
            df["Equity"],
            atol=0.01,
            rtol=0
        ):
            raise ValueError(
                f"Capital incoherent pour {name}"
            )

        # ----------------------------------------------------
        # A. Performance globale
        # ----------------------------------------------------

        results.append({
            "Strategy": name,
            **compute_metrics(df)
        })

        # ----------------------------------------------------
        # B. Stabilite temporelle par annee
        # ----------------------------------------------------

        for year, group in df.groupby(dates.dt.year):

            yearly.append({
                "Strategy": name,
                "Year": year,
                **compute_metrics(group)
            })

    # ========================================================
    # 4. Creation des tableaux
    # ========================================================

    summary = pd.DataFrame(
        results
    ).set_index("Strategy")

    stability = pd.DataFrame(
        yearly
    ).set_index(["Strategy", "Year"])

    # ========================================================
    # 5. Sauvegarde des resultats
    # ========================================================

    summary.to_csv(
        OUTPUT / "performance_validation.csv",
        na_rep="NA"
    )

    stability.to_csv(
        OUTPUT / "performance_by_year_validation.csv",
        na_rep="NA"
    )

    # ========================================================
    # 6. Affichage des performances globales
    # ========================================================

    print("=" * 70)
    print("D06 - PERFORMANCES FINANCIERES")
    print("=" * 70)

    print("\n1. PERFORMANCES GLOBALES")

    print(
        summary.T.to_string(
            float_format="{:.4f}".format,
            na_rep="N/D"
        )
    )

    # ========================================================
    # 7. Affichage de la stabilite temporelle
    # ========================================================

    print("\n2. STABILITE TEMPORELLE PAR ANNEE")

    cols = [
        "Sessions",
        "Cumulative_Return_Pct",
        "Sharpe",
        "Max_Drawdown_Pct"
    ]

    print(
        stability[cols].to_string(
            float_format="{:.4f}".format,
            na_rep="N/D"
        )
    )

    print("\nVerification des capitaux reussie.")

    print("\nResultats sauvegardes dans :", OUTPUT)


# ============================================================
# 8. Execution
# ============================================================

if __name__ == "__main__":
    main()
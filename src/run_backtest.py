import numpy as np
import pandas as pd

from src.backtest import INPUT, OUTPUT, run_backtest

from src.benchmarks import (
    buy_and_hold_strategy,
    cash_strategy
)

from src.performance import FILES, compute_metrics

from src.strategy import (
    generate_signal,
    TRANSACTION_FEE,
    SLIPPAGE
)


# ============================================================
# D06 - Analyse de sensibilite aux couts
# B02 - IWM
# Couts normaux et couts doubles
# ============================================================


def main():

    # ========================================================
    # 1. Chargement des donnees
    # ========================================================

    dates = ["Date", "Target_Date"]

    df = pd.read_csv(
        INPUT,
        parse_dates=dates
    )

    # Strategies a comparer
    strategies = {
        "RF + GARCH": generate_signal,
        "Buy & Hold": buy_and_hold_strategy,
        "Cash": cash_strategy
    }

    rows = []
    journals = []

    # ========================================================
    # 2. Execution des trois strategies
    # ========================================================

    for name, strategy in strategies.items():

        # Journal deja obtenu avec les couts normaux
        ref = pd.read_csv(
            OUTPUT / FILES[name],
            parse_dates=dates
        )

        # Scenario 1 : couts normaux
        # Scenario 2 : couts doubles

        for mult in (1, 2):

            j = run_backtest(
                df,
                cost_multiplier=mult,
                strategy=strategy
            )

            # ================================================
            # 3. Verification du calendrier
            # ================================================

            keys = dates + ["Regime"]

            if (
                len(j) != 501
                or not j[keys].equals(ref[keys])
            ):
                raise ValueError(
                    f"Calendrier ou regimes differents pour {name}"
                )

            # ================================================
            # 4. Verification du scenario normal
            # ================================================

            if mult == 1:

                np.testing.assert_allclose(
                    j["Equity"],
                    ref["Equity"],
                    atol=0.01,
                    rtol=0
                )

            # ================================================
            # 5. Verification des frais et du glissement
            # ================================================

            for col, rate in [
                ("Fees", TRANSACTION_FEE),
                ("Slippage", SLIPPAGE)
            ]:

                np.testing.assert_allclose(
                    j[col],
                    j["Notional"] * rate * mult,
                    atol=1e-8,
                    rtol=0
                )

            # ================================================
            # 6. Verification de la coherence comptable
            # ================================================

            np.testing.assert_allclose(
                j["Net_PnL"],

                j["PnL_Overnight"]
                + j["PnL_Intraday"]
                - j["Total_Cost"],

                atol=1e-7,
                rtol=0
            )

            # Conservation des journaux
            journals.append(
                j.assign(
                    Strategy=name,
                    Cost_x=mult
                )
            )

            # ================================================
            # 7. Analyse globale et par regime
            # ================================================

            for regime in ["Global", "Low", "High"]:

                if regime == "Global":

                    g = j

                else:

                    g = j.loc[
                        j["Regime"] == regime
                    ]

                # Calcul des metriques
                rows.append({

                    "Strategy": name,

                    "Cost_x": mult,

                    "Regime": regime,

                    # Gains pendant la nuit
                    "Night_USD":
                        g["PnL_Overnight"].sum(),

                    # Gains pendant la seance
                    "Intraday_USD":
                        g["PnL_Intraday"].sum(),

                    # Metriques financieres
                    **compute_metrics(g)
                })

    # ========================================================
    # 8. Construction du tableau comparatif
    # ========================================================

    result = pd.DataFrame(rows)

    # Variation du rendement cumule par rapport
    # au scenario normal, en points de pourcentage

    result["Delta_pp"] = (

        result["Cumulative_Return_Pct"]

        - result.groupby(
            ["Strategy", "Regime"]
        )["Cumulative_Return_Pct"].transform("first")
    )

    # ========================================================
    # 9. Sauvegarde des resultats
    # ========================================================

    result.to_csv(
        OUTPUT / "cost_sensitivity_validation.csv",
        index=False,
        na_rep="NA"
    )

    pd.concat(
        journals,
        ignore_index=True
    ).to_csv(
        OUTPUT / "journal_costs_validation.csv",
        index=False
    )

    # ========================================================
    # 10. Comparaison globale
    # ========================================================

    print("=" * 75)
    print("D06 - ANALYSE DE SENSIBILITE AUX COUTS")
    print("=" * 75)

    cols = [
        "Cumulative_Return_Pct",
        "Delta_pp",
        "Sharpe",
        "Transactions",
        "Turnover",
        "Total_Cost_USD",
        "Net_Profit_USD"
    ]

    print("\n1. COMPARAISON GLOBALE")

    global_df = result.loc[
        result["Regime"] == "Global"
    ]

    print(
        global_df
        .set_index(["Strategy", "Cost_x"])[cols]
        .to_string(
            float_format="{:.4f}".format,
            na_rep="N/D"
        )
    )

    # ========================================================
    # 11. Comparaison RF + GARCH par regime
    # ========================================================

    print("\n2. RF + GARCH PAR REGIME")

    rf = result.loc[
        (result["Strategy"] == "RF + GARCH")
        & (result["Regime"] != "Global")
    ]

    detail = [
        "Night_USD",
        "Intraday_USD",
        "Total_Cost_USD",
        "Net_Profit_USD",
        "Cumulative_Return_Pct",
        "Delta_pp",
        "Avg_Daily_Turnover_Pct"
    ]

    print(
        rf
        .set_index(["Regime", "Cost_x"])[detail]
        .to_string(
            float_format="{:.4f}".format,
            na_rep="N/D"
        )
    )

    # ========================================================
    # 12. Decomposition des gains de RF + GARCH
    # ========================================================

    print("\n3. DECOMPOSITION DES GAINS RF + GARCH")

    decomposition = result.loc[
        (result["Strategy"] == "RF + GARCH")
        & (result["Cost_x"] == 1)
    ]

    decomposition_cols = [
        "Night_USD",
        "Intraday_USD",
        "Total_Cost_USD",
        "Net_Profit_USD"
    ]

    print(
        decomposition
        .set_index("Regime")[decomposition_cols]
        .to_string(
            float_format="{:.4f}".format
        )
    )

    print("\nTous les controles sont valides.")

    print("\nResultats sauvegardes dans :", OUTPUT)


# ============================================================
# 13. Execution
# ============================================================

if __name__ == "__main__":
    main()
import numpy as np
import pandas as pd

from src.backtest import OUTPUT
from src.performance import FILES, compute_metrics
from src.strategy import ENTRY_THRESHOLD


# ============================================================
# D06 - Analyse des regimes de volatilite
# B02 - IWM
# Comparaison High et Low
# ============================================================


def main():

    rows = []
    reference = None

    keys = ["Date", "Target_Date", "Regime"]

    # ========================================================
    # 1. Chargement des journaux des trois strategies
    # ========================================================

    for name, filename in FILES.items():

        df = pd.read_csv(
            OUTPUT / filename,
            parse_dates=["Date", "Target_Date"]
        )

        # ====================================================
        # 2. Verification des regimes
        # ====================================================

        expected_regimes = {
            "High": 178,
            "Low": 323
        }

        if (
            df["Regime"].value_counts().to_dict()
            != expected_regimes
            or len(df) != 501
        ):
            raise ValueError(
                f"Regimes incorrects pour {name}"
            )

        # Verification des memes dates
        # et des memes regimes

        if reference is None:

            reference = df[keys].copy()

        elif not df[keys].equals(reference):

            raise ValueError(
                f"Dates ou regimes differents pour {name}"
            )

        # Performance globale de la strategie
        total = compute_metrics(df)

        parts = []

        # ====================================================
        # 3. Calcul des performances par regime
        # ====================================================

        for regime in ["Low", "High"]:

            g = df.loc[
                df["Regime"] == regime
            ].copy()

            # Reutilisation des metriques de l'etape 6
            m = compute_metrics(g)

            # Rendement moyen net en points de base
            m["Mean_Net_bps"] = (
                10000 * g["Net_Return"].mean()
            )

            # Nombre de seances avec exposition
            # apres execution a l'ouverture
            m["Active_Sessions"] = int(
                (g["Exposure_Open"] > 0).sum()
            )

            # Cout moyen par seance
            m["Cost_Per_Day_USD"] = (
                g["Total_Cost"].mean()
            )

            parts.append(m)

            rows.append({
                "Strategy": name,
                "Regime": regime,
                **m
            })

        # ====================================================
        # 4. Verification de la coherence des resultats
        # ====================================================

        # Les sommes High + Low doivent retrouver
        # les resultats du backtest global

        for col in [
            "Sessions",
            "Transactions",
            "Net_Profit_USD",
            "Total_Cost_USD",
            "Turnover"
        ]:

            if not np.isclose(
                sum(p[col] for p in parts),
                total[col],
                rtol=1e-10,
                atol=1e-7
            ):
                raise ValueError(
                    f"Ecart pour {name} sur {col}"
                )

        # Verification des rendements composes
        growth = np.prod([
            1 + p["Cumulative_Return_Pct"] / 100
            for p in parts
        ])

        if not np.isclose(
            growth,
            1 + total["Cumulative_Return_Pct"] / 100
        ):
            raise ValueError(
                f"Rendement incoherent pour {name}"
            )

        # ====================================================
        # 5. Analyse des previsions Random Forest
        # ====================================================

        if name == "RF + GARCH":

            print("=" * 70)
            print("ANALYSE DES PREVISIONS PAR REGIME")
            print("=" * 70)

            for regime in ["Low", "High"]:

                g = df.loc[
                    df["Regime"] == regime
                ].copy()

                # Previsions depassant le seuil d'achat
                mask = (
                    g["Prevision_simple"] > ENTRY_THRESHOLD
                )

                # Rendement brut reel entre ouverture
                # et cloture de la seance d'execution

                intraday = 10000 * (
                    g["Close_t1"] / g["Open_t1"] - 1
                )

                if mask.any():

                    avg = f"{intraday[mask].mean():.4f}"

                else:

                    avg = "N/D"

                print(f"\\nRegime : {regime}")

                print(
                    "Nombre de seances :",
                    len(g)
                )

                print(
                    "Previsions superieures au seuil :",
                    mask.sum()
                )

                print(
                    "Frequence des previsions favorables :",
                    f"{mask.mean():.2%}"
                )

                print(
                    "Rendement intraday moyen"
                    " sur previsions favorables (pb) :",
                    avg
                )

                print(
                    "Rendement intraday moyen"
                    " toutes seances (pb) :",
                    round(intraday.mean(), 4)
                )

    # ========================================================
    # 6. Tableau comparatif
    # ========================================================

    result = pd.DataFrame(rows)

    # Reference Buy & Hold pour chaque regime
    bh = result.loc[
        result["Strategy"] == "Buy & Hold"
    ].set_index("Regime")

    # Difference de rendement moyen net
    # par rapport au Buy & Hold

    result["Excess_vs_BH_bps"] = (

        result["Mean_Net_bps"]

        - result["Regime"].map(
            bh["Mean_Net_bps"]
        )
    )

    # ========================================================
    # 7. Sauvegarde des resultats
    # ========================================================

    result.to_csv(
        OUTPUT / "performance_by_regime_validation.csv",
        index=False,
        na_rep="NA"
    )

    # ========================================================
    # 8. Affichage des resultats
    # ========================================================

    cols = [
        "Sessions",
        "Active_Sessions",
        "Mean_Net_bps",
        "Excess_vs_BH_bps",
        "Cumulative_Return_Pct",
        "Annualized_Volatility_Pct",
        "Sharpe",
        "Max_Drawdown_Pct",
        "Worst_Day_Return_Pct",
        "Net_Profit_USD",
        "Transactions",
        "Fees_USD",
        "Slippage_USD",
        "Total_Cost_USD",
        "Cost_Per_Day_USD",
        "Turnover",
        "Avg_Daily_Turnover_Pct",
        "Avg_Exposure_Pct",
        "VaR_95_Pct",
        "ES_95_Pct",
        "VaR_99_Pct",
        "ES_99_Pct"
    ]

    for regime in ["Low", "High"]:

        print("\n" + "=" * 70)
        print(f"PERFORMANCES - REGIME {regime}")
        print("=" * 70)

        table = result.loc[
            result["Regime"] == regime
        ].set_index("Strategy")

        print(
            table[cols].T.to_string(
                float_format="{:.4f}".format,
                na_rep="N/D"
            )
        )

    # ========================================================
    # 9. Comparaison directe RF + GARCH
    # ========================================================

    print("\n" + "=" * 70)
    print("COMPARAISON RF + GARCH : LOW VS HIGH")
    print("=" * 70)

    rf = result.loc[
        result["Strategy"] == "RF + GARCH"
    ].set_index("Regime")

    print(
        rf[cols].T.to_string(
            float_format="{:.4f}".format,
            na_rep="N/D"
        )
    )

    print("\nTous les controles de coherence sont valides.")

    print("\nResultats sauvegardes dans :", OUTPUT)


# ============================================================
# 10. Execution
# ============================================================

if __name__ == "__main__":
    main()
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.strategy import INITIAL_CAPITAL


# ============================================================
# D06 - Strategies de reference
# B02 - IWM
# Buy & Hold et Cash
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data" / "processed"
    / "backtest" / "backtest_validation.csv"
)

OUTPUT = ROOT / "reports" / "backtest"


# ============================================================
# 1. Strategie Buy & Hold
# ============================================================

def buy_and_hold_strategy(
    prediction,
    sigma,
    current_weight
):
    """
    Acheter IWM a la premiere ouverture disponible
    puis conserver les parts jusqu'a la fin.
    """

    if current_weight == 0:

        return {
            "Signal": "BUY",
            "Target_Weight": 1.0,
            "Risk_Weight": 1.0,
            "Reason": "Achat initial Buy and Hold"
        }

    return {
        "Signal": "HOLD",
        "Target_Weight": current_weight,
        "Risk_Weight": 1.0,
        "Reason": "Conservation des parts IWM"
    }


# ============================================================
# 2. Strategie Cash
# ============================================================

def cash_strategy(
    prediction,
    sigma,
    current_weight
):
    """
    Conserver la totalite du capital en liquidites.
    Taux de remuneration du cash fixe a zero.
    """

    return {
        "Signal": "CASH",
        "Target_Weight": 0.0,
        "Risk_Weight": 0.0,
        "Reason": "Maintien en liquidites"
    }


# ============================================================
# 3. Calcul des resultats de chaque strategie
# ============================================================

def summarize_strategy(journal, strategy_name):

    final_capital = journal["Equity"].iloc[-1]

    net_profit = final_capital - INITIAL_CAPITAL

    cumulative_return = (
        final_capital / INITIAL_CAPITAL - 1
    )

    transactions = (
        journal["Quantity"] != 0
    ).sum()

    return {

        "Strategy": strategy_name,

        "Initial_Capital": INITIAL_CAPITAL,

        "Final_Capital": final_capital,

        "Net_Profit": net_profit,

        "Cumulative_Return_Pct":
            cumulative_return * 100,

        "Transactions": int(transactions),

        "Total_Fees": journal["Fees"].sum(),

        "Total_Slippage": journal["Slippage"].sum(),

        "Total_Cost": journal["Total_Cost"].sum(),

        "Turnover": journal["Turnover"].sum(),

        "Max_Drawdown_Pct":
            journal["Drawdown"].min() * 100,

        "Average_Exposure_Pct":
            journal["Exposure_Open"].mean() * 100
    }


# ============================================================
# 4. Execution des strategies
# ============================================================

if __name__ == "__main__":

    # Chargement des donnees de validation
    df = pd.read_csv(
        INPUT,
        parse_dates=["Date", "Target_Date"]
    )

    # --------------------------------------------------------
    # A. Random Forest + GARCH
    # --------------------------------------------------------

    journal_rf = run_backtest(
        df,
        cost_multiplier=1
    )

    # --------------------------------------------------------
    # B. Buy & Hold
    # --------------------------------------------------------

    journal_bh = run_backtest(
        df,
        cost_multiplier=1,
        strategy=buy_and_hold_strategy
    )

    # --------------------------------------------------------
    # C. Cash
    # --------------------------------------------------------

    journal_cash = run_backtest(
        df,
        cost_multiplier=1,
        strategy=cash_strategy
    )

    # ========================================================
    # 5. Verification de la coherence
    # ========================================================

    # Meme nombre de seances
    assert len(journal_rf) == 501
    assert len(journal_bh) == 501
    assert len(journal_cash) == 501

    # Memes dates d'execution
    assert journal_rf["Target_Date"].equals(
        journal_bh["Target_Date"]
    )

    assert journal_rf["Target_Date"].equals(
        journal_cash["Target_Date"]
    )

    # Buy & Hold : un seul achat
    assert (
        journal_bh["Trade"] == "BUY"
    ).sum() == 1

    # Buy & Hold : aucune vente
    assert (
        journal_bh["Trade"] == "SELL"
    ).sum() == 0

    # Achat a la premiere ouverture
    assert journal_bh["Trade"].iloc[0] == "BUY"

    # Nombre de parts constant
    assert journal_bh["Shares"].nunique() == 1

    # Cash : aucune transaction
    assert (
        journal_cash["Quantity"] == 0
    ).all()

    # Cash : capital constant
    assert np.allclose(
        journal_cash["Equity"],
        INITIAL_CAPITAL
    )

    # Cash : aucun cout
    assert np.isclose(
        journal_cash["Total_Cost"].sum(),
        0
    )

    # Controle des contraintes financieres
    for journal in [
        journal_rf,
        journal_bh,
        journal_cash
    ]:

        assert (journal["Cash"] >= 0).all()

        assert (journal["Shares"] >= 0).all()

        assert journal["Exposure_Open"].between(
            0, 1
        ).all()

        assert journal["Exposure_Close"].between(
            0, 1
        ).all()

    # ========================================================
    # 6. Tableau comparatif
    # ========================================================

    comparison = pd.DataFrame([

        summarize_strategy(
            journal_rf,
            "RF + GARCH"
        ),

        summarize_strategy(
            journal_bh,
            "Buy & Hold"
        ),

        summarize_strategy(
            journal_cash,
            "Cash"
        )
    ])

    # ========================================================
    # 7. Sauvegarde des resultats
    # ========================================================

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    journal_bh.to_csv(
        OUTPUT / "buy_and_hold_validation.csv",
        index=False
    )

    journal_cash.to_csv(
        OUTPUT / "cash_validation.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT / "comparison_validation.csv",
        index=False
    )

    # ========================================================
    # 8. Affichage des resultats
    # ========================================================

    print("=" * 65)
    print("D06 - COMPARAISON DES STRATEGIES")
    print("=" * 65)

    print("\n1. VERIFICATION BUY & HOLD")

    print(
        "Nombre de parts achetees :",
        journal_bh["Shares"].iloc[0]
    )

    print(
        "Liquidites restantes :",
        round(journal_bh["Cash"].iloc[0], 2)
    )

    print(
        "Couts totaux :",
        round(journal_bh["Total_Cost"].sum(), 2)
    )

    print(
        "Capital final :",
        round(journal_bh["Equity"].iloc[-1], 2)
    )

    print("\n2. VERIFICATION CASH")

    print(
        "Capital final :",
        journal_cash["Equity"].iloc[-1]
    )

    print(
        "Nombre de transactions :",
        (journal_cash["Quantity"] != 0).sum()
    )

    print("\n3. COMPARAISON DES PERFORMANCES")

    print(
        comparison
        .set_index("Strategy")
        .T
        .to_string(
            float_format="{:.4f}".format
        )
    )

    print("\n4. CONTROLES")

    print("Toutes les verifications sont valides.")

    print("\nResultats sauvegardes dans :", OUTPUT)
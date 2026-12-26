from math import floor, isclose
from pathlib import Path

import pandas as pd

from src.strategy import (
    INITIAL_CAPITAL,
    TRANSACTION_FEE,
    SLIPPAGE,
    generate_signal
)


# ============================================================
# D06 - Moteur de backtesting
# B02 - IWM
# Random Forest + GARCH(1,1)
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data" / "processed"
    / "backtest" / "backtest_validation.csv"
)

OUTPUT = ROOT / "reports" / "backtest"


# ============================================================
# 1. Calcul de la quantite a acheter ou a vendre
# ============================================================

def order_size(signal, w, cash, shares, price, cost):
    """
    Calcule le nombre de parts entieres a echanger.

    Quantite positive : achat
    Quantite negative : vente
    Quantite nulle : aucune transaction
    """

    # Vente totale
    if signal == "SELL":
        return -shares

    # Conservation de la position
    if signal in ("HOLD", "CASH"):
        return 0

    # Capital disponible a l'ouverture
    capital = cash + shares * price

    # Ecart entre position cible et position actuelle
    gap = w * capital / price - shares

    # Achat ou renforcement
    if signal == "BUY":

        # Quantite maximale achetable avec les frais
        affordable = floor(
            cash / (price * (1 + cost))
        )

        # Quantite respectant l'exposition cible apres couts
        quantity = floor(
            gap / (1 + w * cost)
        )

        return max(0, min(affordable, quantity))

    # Vente partielle pour reduire le risque
    if signal == "REDUCE":

        quantity = floor(
            gap / (1 - w * cost)
        )

        return max(-shares, min(0, quantity))

    raise ValueError(f"Signal inconnu : {signal}")


# ============================================================
# 2. Fonction principale de backtesting
# ============================================================

def run_backtest(
    df,
    cost_multiplier=1,
    strategy=generate_signal
):
    """
    Simulation chronologique d'un portefeuille long/cash.

    cost_multiplier = 1 : couts normaux
    cost_multiplier = 2 : couts doubles
    """

    if df.empty or cost_multiplier not in (1, 2):
        raise ValueError("Donnees ou multiplicateur invalide.")

    # Initialisation des couts
    fee_rate = TRANSACTION_FEE * cost_multiplier
    slip_rate = SLIPPAGE * cost_multiplier

    # Initialisation du portefeuille
    cash = INITIAL_CAPITAL
    shares = 0

    # Capital maximal historique
    peak = INITIAL_CAPITAL

    # Journal du backtest
    rows = []

    # ========================================================
    # 3. Simulation seance par seance
    # ========================================================

    for r in df.itertuples(index=False):

        # Verification du calendrier
        if (
            r.Target_Date <= r.Date
            or (
                rows
                and r.Date != rows[-1]["Target_Date"]
            )
        ):
            raise ValueError(
                f"Calendrier incoherent le {r.Date}"
            )

        # ----------------------------------------------------
        # A. Decision apres la cloture du jour t
        # ----------------------------------------------------

        # Capital a la cloture
        start = cash + shares * r.Close_t

        # Exposition actuelle
        weight = shares * r.Close_t / start

        # Generation du signal
        decision = strategy(
            r.Prevision_simple,
            r.Sigma,
            weight
        )

        signal = decision["Signal"]
        target = decision["Target_Weight"]

        if not 0 <= target <= 1:
            raise ValueError("Exposition cible invalide.")

        # ----------------------------------------------------
        # B. Execution a l'ouverture du jour t+1
        # ----------------------------------------------------

        price = r.Open_t1

        # Capital avant transaction
        before = cash + shares * price

        # Gain ou perte pendant la nuit
        # Uniquement sur les anciennes parts
        overnight = shares * (
            price - r.Close_t
        )

        # Calcul du nombre de parts a echanger
        delta = order_size(
            signal,
            target,
            cash,
            shares,
            price,
            fee_rate + slip_rate
        )

        # ----------------------------------------------------
        # C. Calcul des frais et du glissement
        # ----------------------------------------------------

        volume = abs(delta) * price

        fees = volume * fee_rate

        slippage = volume * slip_rate

        costs = fees + slippage

        # ----------------------------------------------------
        # D. Mise a jour du portefeuille
        # ----------------------------------------------------

        cash -= delta * price + costs

        shares += delta

        # Verification des contraintes financieres
        if cash < -1e-8 or shares < 0:
            raise ValueError(
                f"Emprunt ou vente a decouvert le "
                f"{r.Target_Date}"
            )

        # Correction des erreurs numeriques infinitesimales
        cash = max(0.0, cash)

        # Exposition apres execution
        exposure = (
            shares * price
            / (cash + shares * price)
        )

        # ----------------------------------------------------
        # E. Valorisation a la cloture du jour t+1
        # ----------------------------------------------------

        # Gain ou perte pendant la seance
        intraday = shares * (
            r.Close_t1 - price
        )

        # Capital final de la seance
        end = cash + shares * r.Close_t1

        # Mise a jour du capital maximal
        peak = max(peak, end)

        # Verification de la coherence comptable
        if not isclose(
            end - start,
            overnight + intraday - costs,
            abs_tol=1e-7
        ):
            raise ValueError(
                f"Ecart comptable le {r.Target_Date}"
            )

        # ----------------------------------------------------
        # F. Enregistrement dans le journal
        # ----------------------------------------------------

        rows.append({

            # Dates et informations du modele
            "Date": r.Date,
            "Target_Date": r.Target_Date,
            "Regime": r.Regime,
            "Prevision_simple": r.Prevision_simple,
            "Sigma": r.Sigma,

            # Decision
            "Signal": signal,
            "Reason": decision["Reason"],
            "Weight_t": weight,
            "Target_Weight": target,

            # Prix
            "Open_t1": price,
            "Close_t1": r.Close_t1,

            # Transaction executee
            "Trade": (
                "BUY" if delta > 0
                else "SELL" if delta < 0
                else "NONE"
            ),

            "Quantity": delta,
            "Shares": shares,
            "Cash": cash,

            # Couts de transaction
            "Notional": volume,
            "Fees": fees,
            "Slippage": slippage,
            "Total_Cost": costs,

            # Turnover et exposition
            "Turnover": volume / before,
            "Exposure_Open": exposure,

            "Exposure_Close": (
                shares * r.Close_t1 / end
            ),

            # Gains et pertes
            "PnL_Overnight": overnight,
            "PnL_Intraday": intraday,
            "Net_PnL": end - start,

            # Performance du portefeuille
            "Equity": end,
            "Net_Return": end / start - 1,
            "Drawdown": end / peak - 1
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. Execution et sauvegarde
# ============================================================

if __name__ == "__main__":

    # Chargement des donnees preparees
    df = pd.read_csv(
        INPUT,
        parse_dates=["Date", "Target_Date"]
    )

    # Execution du backtest avec couts normaux
    journal = run_backtest(df)

    # Extraction des transactions effectivement executees
    trades = journal.loc[
        journal["Quantity"] != 0
    ]

    # Creation du dossier de sortie
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarde du journal complet
    journal.to_csv(
        OUTPUT / "journal_validation.csv",
        index=False
    )

    # Sauvegarde des transactions
    trades.to_csv(
        OUTPUT / "trades_validation.csv",
        index=False
    )

    # ========================================================
    # 5. Affichage des resultats
    # ========================================================

    print("=" * 60)
    print("D06 - BACKTEST RANDOM FOREST + GARCH")
    print("=" * 60)

    cols = [
        "Date",
        "Target_Date",
        "Signal",
        "Trade",
        "Quantity",
        "Shares",
        "Total_Cost",
        "Equity"
    ]

    print("\n1. PREMIERES SEANCES")

    print(
    journal[cols]
    .head()
    .to_string(
        index=False,
        float_format="{:.2f}".format
    )
)

    print("\n2. REPARTITION DES SIGNAUX")

    print(journal["Signal"].value_counts())

    print("\n3. TRANSACTIONS EXECUTEES")

    print(trades["Trade"].value_counts())

    print("\n4. RESULTATS DU BACKTEST")

    print("Nombre de seances :", len(journal))

    print("Nombre de transactions :", len(trades))

    print("Capital initial (USD) :", INITIAL_CAPITAL)

    print(
        "Capital final (USD) :",
        round(journal["Equity"].iloc[-1], 2)
    )

    print(
        "Gain net (USD) :",
        round(
            journal["Equity"].iloc[-1]
            - INITIAL_CAPITAL,
            2
        )
    )

    print(
        "Rendement cumule :",
        f"{journal['Equity'].iloc[-1] / INITIAL_CAPITAL - 1:.4%}"
    )

    print(
        "Frais totaux (USD) :",
        round(journal["Fees"].sum(), 2)
    )

    print(
        "Glissement total (USD) :",
        round(journal["Slippage"].sum(), 2)
    )

    print(
        "Couts totaux (USD) :",
        round(journal["Total_Cost"].sum(), 2)
    )

    print(
        "Turnover cumule :",
        round(journal["Turnover"].sum(), 4)
    )

    print(
        "Drawdown maximal :",
        f"{journal['Drawdown'].min():.4%}"
    )

    print("\n5. VERIFICATION DES CONTRAINTES")

    print("Cash negatif :", (journal["Cash"] < 0).sum())

    print(
        "Positions negatives :",
        (journal["Shares"] < 0).sum()
    )

    print(
        "Exposition superieure a 100% :",
        (journal["Exposure_Open"] > 1).sum()
    )

    print(
        "Valeurs manquantes :",
        journal.isna().sum().sum()
    )

    print("\nResultats sauvegardes dans :", OUTPUT)
"""D08 B02 IWM – moteur de simulation en mémoire, sans courtier.

python -m src.paper --demo       : données synthétiques hors ligne
python -m src.paper --check-d06  : comparaison sur la seule validation D06

La commande ne modifie aucun journal. À l'étape suivante, appeler
process_session(state, date_iso) puis persister ensemble l'état et la ligne.
"""

import argparse
import hashlib
import json
from datetime import date
from math import expm1, isclose, isfinite
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

from src import strategy as strat
from src.backtest import order_size, run_backtest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/paper_trading.json"
FORECASTS = ROOT / "reports/paper_trading/forecasts"
SNAPSHOTS = ROOT / "data/paper_trading/snapshots"
VALIDATION = ROOT / "data/processed/backtest/backtest_validation.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_source_hash(name, expected):
    """Contrôler le fichier source sans modifier le fichier ni le gel.

    Git peut convertir LF et CRLF à la récupération du dépôt. Seuls les
    retours à la ligne sont convertis en mémoire, jamais les espaces,
    l'indentation ou la dernière ligne. Les CSV et le JSON restent vérifiés
    sur leurs octets d'origine par digest().
    """
    raw = (ROOT / name).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual == expected:
        return "octets identiques"

    # Arrêt en cas de retour chariot isolé ou de séquence ambiguë.
    lf = raw.replace(b"\r\n", b"\n")
    require(b"\r" not in lf, f"{name} : retours chariot isolés. Vérifier le fichier.")
    lf_hash = hashlib.sha256(lf).hexdigest()
    if lf_hash == expected:
        return "correspondance après conversion en LF"

    crlf_hash = hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()
    if crlf_hash == expected:
        return "correspondance après conversion en CRLF"

    raise ValueError(
        f"Écart avec le gel pour {name}. Les fins de ligne ne suffisent pas "
        "à expliquer cet écart.\n"
        f"Empreinte gelée : {expected}\n"
        f"Empreinte brute : {actual}\n"
        f"Empreinte LF    : {lf_hash}\n"
        f"Empreinte CRLF  : {crlf_hash}\n"
        "Vérifier les différences avec la version gelée avant de continuer."
    )


def frozen_config(*, verbose=False):
    frozen = read_json(CONFIG)
    cfg = frozen["config"]
    require(cfg["mode"] == "paper_only" and cfg["asset"] == "IWM"
            and cfg["decision"] == "after_close_t" and cfg["execution"] == "next_session_open"
            and cfg["signal_transform"] == "expm1" and cfg["initial_shares"] == 0,
            "Protocole incompatible avec D08.")
    for name in ("src/strategy.py", "src/backtest.py"):
        result = check_source_hash(name, cfg["code_sha256"][name])
        if verbose:
            print(f"[OK] {name} : {result}")
    rules = dict(initial_capital_usd=strat.INITIAL_CAPITAL,
                 fee=strat.TRANSACTION_FEE, slippage=strat.SLIPPAGE,
                 entry_threshold=strat.ENTRY_THRESHOLD, trading_days=strat.TRADING_DAYS,
                 target_volatility=strat.TARGET_VOLATILITY, rebalance_band=strat.REBALANCE_BAND)
    require(cfg["rules"] == rules, "Les paramètres D06 ont changé.")
    return frozen


def initial_state():
    """À utiliser uniquement au démarrage d'un nouveau portefeuille fictif."""
    frozen_config()
    return {"mode": "paper_only", "config_sha256": digest(CONFIG),
            "Sessions": 0, "Date": None, "Close": None,
            "Cash": strat.INITIAL_CAPITAL, "Shares": 0,
            "Equity": strat.INITIAL_CAPITAL, "Peak": strat.INITIAL_CAPITAL,
            "Decision": None}


def _settle(state, day, opening, close):
    """Exécuter uniquement la décision antérieure. Aucun accès à la prévision du jour."""
    day = str(day)
    opening, close = float(opening), float(close)
    cash, shares = state["Cash"], state["Shares"]
    prev = state["Decision"]
    require(state["mode"] == "paper_only" and type(shares) is int and shares >= 0
            and isfinite(cash) and cash >= 0, "Portefeuille invalide.")
    require(all(isfinite(x) and x > 0 for x in (opening, close, state["Equity"], state["Peak"])),
            "Prix ou capital invalide.")
    if prev is None:
        require(state["Date"] is None and state["Sessions"] == 0 and shares == 0
                and cash == strat.INITIAL_CAPITAL, "Décision précédente manquante.")
        signal, target, old_close = None, 0.0, opening
    else:
        require(prev["Date"] == state["Date"] < day == prev["Target_Date"],
                "Séance répétée, manquante ou différente de l'échéance prévue.")
        old_close = state["Close"]
        require(isfinite(old_close) and old_close > 0, "Clôture précédente invalide.")
        signal, target = prev["Signal"], prev["Target_Weight"]
        require(0 <= target <= 1, "Exposition cible invalide.")

    start = cash + shares * old_close
    require(isclose(start, state["Equity"], rel_tol=0, abs_tol=1e-7)
            and state["Peak"] >= start > 0, "État comptable incohérent.")
    before = cash + shares * opening
    overnight = shares * (opening - old_close)
    qty = 0 if prev is None else order_size(
        signal, target, cash, shares, opening, strat.TRANSACTION_FEE + strat.SLIPPAGE)
    volume = abs(qty) * opening
    fees = volume * strat.TRANSACTION_FEE
    slip = volume * strat.SLIPPAGE
    costs = fees + slip
    cash -= qty * opening + costs
    shares += qty
    require(cash >= -1e-8 and shares >= 0, "Emprunt ou vente à découvert.")
    cash = max(0.0, cash)
    intraday = shares * (close - opening)
    equity = cash + shares * close
    peak = max(state["Peak"], equity)
    require(isfinite(equity) and equity > 0 and isclose(
        equity - start, overnight + intraday - costs, rel_tol=0, abs_tol=1e-7),
        "Écart comptable sur la séance.")
    row = {
        "Date": day, "Open": opening, "Close": close,
        "Previous_Date": state["Date"], "Previous_Signal": signal,
        "Trade": "BUY" if qty > 0 else "SELL" if qty < 0 else "NONE",
        "Quantity": qty, "Shares": shares, "Cash": cash, "Notional": volume,
        "Fees": fees, "Slippage": slip, "Total_Cost": costs,
        "Turnover": volume / before, "Exposure_Open": shares * opening / (cash + shares * opening),
        "Exposure_Close": shares * close / equity, "PnL_Overnight": overnight,
        "PnL_Intraday": intraday, "Net_PnL": equity - start, "Equity": equity,
        "Net_Return": equity / start - 1, "Drawdown": equity / peak - 1,
    }
    require(0 <= row["Exposure_Open"] <= 1 and 0 <= row["Exposure_Close"] <= 1,
            "Exposition hors limites.")
    return row, peak


def _step(state, day, target, opening, close, prediction, sigma):
    """À la clôture, produire la décision suivante sans connaître son prix d'exécution."""
    require(str(day) < str(target), "Échéance invalide.")
    row, peak = _settle(state, day, opening, close)
    decision = strat.generate_signal(float(prediction), float(sigma), row["Exposure_Close"])
    decision.update(Date=str(day), Target_Date=str(target),
                    Prevision_simple=float(prediction), Sigma=float(sigma))
    row.update(decision)
    updated = {**state, "Date": str(day), "Close": float(close),
               "Cash": row["Cash"], "Shares": row["Shares"], "Equity": row["Equity"],
               "Peak": peak, "Decision": decision, "Sessions": state["Sessions"] + 1}
    return updated, row


def _utc(value):
    stamp = pd.Timestamp(value)
    require(stamp.tzinfo is not None, "Horodatage sans fuseau horaire.")
    return stamp.tz_convert("UTC")


def process_session(state, date_iso):
    """Traiter une clôture post-gel avec l'archive de l'étape 4. Aucun fichier écrit."""
    day = date.fromisoformat(date_iso).isoformat()
    frozen = frozen_config()
    sha = digest(CONFIG)
    forecast_path = FORECASTS / f"{day}.json"
    f = read_json(forecast_path)
    require(f["status"] == "FORECAST_ONLY" and f["mode"] == "paper_only"
            and f["Date"] == day and state["config_sha256"] == sha == f["config_sha256"],
            "Prévision non admissible ou gel incohérent.")
    start = pd.Timestamp(day)
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=start.date(), end_date=(start + pd.Timedelta(days=15)).date())
    require(len(schedule) >= 2 and schedule.index[0] == start, "Date hors séance NYSE.")
    target = str(schedule.index[1].date())
    today = schedule.iloc[0]
    opening_next = schedule.iloc[1]["market_open"]
    require(target == f["Target_Date"] and _utc(f["next_open_utc"]) == opening_next,
            "Échéance différente de la prochaine séance.")
    require(_utc(frozen["frozen_at_utc"]) < today.market_open
            and today.market_close <= _utc(f["acquired_utc"]) <= _utc(f["computed_at_utc"]),
            "Séance antérieure au gel ou données trop précoces.")
    if state["Decision"] is not None:
        prev = state["Decision"]
        require(_utc(prev["decision_utc"]) < today.market_open,
                "La décision précédente est postérieure à l'ouverture.")
        expected = strat.generate_signal(prev["Prevision_simple"], prev["Sigma"],
                                         state["Shares"] * state["Close"] / state["Equity"])
        require(all(prev[k] == v for k, v in expected.items()), "Décision précédente altérée.")
    require(isclose(expm1(f["Prevision"]), f["Prevision_simple"], rel_tol=1e-12, abs_tol=1e-15),
            "Conversion du rendement incorrecte.")
    folder = (SNAPSHOTS.parent / f["snapshot"]).resolve()
    require(folder.parent == SNAPSHOTS.resolve(), "Chemin de collecte invalide.")
    meta = read_json(folder / "metadata.json")
    require(meta["last_date"] == day and meta["snapshot"] == f["snapshot"]
            and meta["sha256"] == f["snapshot_sha256"] and meta["auto_adjust"] is True
            and meta["acquired_utc"] == f["acquired_utc"]
            and _utc(meta["frozen_at_utc"]) == _utc(frozen["frozen_at_utc"]),
            "Collecte incompatible avec la prévision.")
    for ticker in ("IWM", "SPY"):
        require(digest(folder / f"{ticker}.csv") == meta["sha256"][ticker],
                f"Collecte modifiée pour {ticker}.")
    prices = pd.read_csv(folder / "IWM.csv", usecols=["Date", "Open", "Close"],
                         dtype={"Date": str}).set_index("Date")
    require(prices.index.is_unique and prices.index.is_monotonic_increasing
            and prices.index[-1] == day, "Dates IWM incohérentes.")
    if state["Shares"] > 0:
        # Éviter un faux gain de nuit si la série ajustée a été révisée.
        require(state["Date"] == prices.index[-2] and isclose(
            float(prices.iloc[-2]["Close"]), state["Close"], rel_tol=1e-5),
            "Ancienne clôture révisée. Vérifier les ajustements avant de continuer.")
    new, row = _step(state, day, target, prices.iloc[-1]["Open"], prices.iloc[-1]["Close"],
                     f["Prevision_simple"], f["Sigma"])
    now = pd.Timestamp.now(tz="UTC")
    require(_utc(f["computed_at_utc"]) <= now < opening_next,
            "Prévision future ou échéance dépassée. Aucun signal antidaté.")
    new["Decision"]["decision_utc"] = now.isoformat()
    row.update(decision_utc=now.isoformat(), mode="paper_only", config_sha256=sha,
               snapshot=f["snapshot"], forecast_sha256=digest(forecast_path),
               computed_at_utc=f["computed_at_utc"], Prevision=f["Prevision"])
    return new, row


def _compare(data):
    """Rejouer en mémoire et confronter chaque transaction à run_backtest du D06."""
    ref = run_backtest(data)
    state = initial_state()
    rows = []
    for i, x in enumerate(data.itertuples(index=False)):
        opening = data.iloc[i - 1]["Open_t1"] if i else x.Close_t
        state, row = _step(state, str(x.Date.date()), str(x.Target_Date.date()),
                           opening, x.Close_t, x.Prevision_simple, x.Sigma)
        if i:
            rows.append(row)
        require(row["Signal"] == ref.iloc[i]["Signal"] and row["Reason"] == ref.iloc[i]["Reason"]
                and row["Target_Weight"] == ref.iloc[i]["Target_Weight"],
                f"Décision différente du D06 le {x.Date}.")
    # Valoriser la dernière échéance sans inventer de nouvelle prévision.
    last, _ = _settle(state, str(x.Target_Date.date()), x.Open_t1, x.Close_t1)
    rows.append(last)
    actual = pd.DataFrame(rows)
    fields = ["Trade", "Quantity", "Shares", "Cash", "Notional", "Fees", "Slippage",
              "Total_Cost", "Turnover", "Exposure_Open", "Exposure_Close", "PnL_Overnight",
              "PnL_Intraday", "Net_PnL", "Equity", "Net_Return", "Drawdown"]
    pd.testing.assert_frame_equal(actual[fields], ref[fields], check_dtype=False,
                                  check_exact=False, atol=1e-7, rtol=1e-12)
    return ref


def demo():
    # Six décisions fictives, dont un renforcement et une réduction de risque.
    days = pd.to_datetime(["2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
                           "2024-02-07", "2024-02-08", "2024-02-09"])
    close = [100, 101, 103, 102, 105, 104, 103]
    data = pd.DataFrame(dict(Date=days[:-1], Target_Date=days[1:], Regime="DEMO",
                            Close_t=close[:-1], Open_t1=[100, 100, 104, 103, 106, 102],
                            Close_t1=close[1:], Prevision_simple=[.002, .003, .001, .003, .003, -.001],
                            Sigma=[.015, .015, .010, .009, .025, .010]))
    ref = _compare(data)
    require(ref.Signal.tolist() == ["CASH", "BUY", "HOLD", "BUY", "REDUCE", "SELL"],
            "Séquence de signaux inattendue.")
    require(ref.Trade.tolist() == ["NONE", "BUY", "NONE", "BUY", "SELL", "SELL"]
            and ref.Shares.iloc[-1] == 0, "Transactions de démonstration inattendues.")
    print("DÉMO HORS LIGNE - PRIX ET PRÉVISIONS SYNTHÉTIQUES")
    print(ref[["Date", "Signal", "Target_Date", "Trade", "Quantity", "Shares",
               "Total_Cost", "Equity"]].to_string(index=False, float_format="{:.2f}".format))
    return ref


def main():
    parser = argparse.ArgumentParser(description="D08 - Vérification locale sans écriture")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="Démonstration synthétique")
    group.add_argument("--check-d06", action="store_true", help="Contrôle sur Validation")
    args = parser.parse_args()
    frozen_config(verbose=True)
    if args.check_d06:
        data = pd.read_csv(VALIDATION, parse_dates=["Date", "Target_Date"])
        require(len(data) == 501 and data.Date.iloc[0] == pd.Timestamp("2023-01-03")
                and data.Target_Date.iloc[-1] == pd.Timestamp("2024-12-31"),
                "Fichier de validation D06 inattendu.")
        print("VALIDATION D06 - CONTRÔLE HISTORIQUE UNIQUEMENT")
        ref = _compare(data)
    else:
        ref = demo()
    print(f"[OK] Concordance D06 sur {len(ref)} décisions et leurs exécutions.")
    print("Transactions :", int((ref.Quantity != 0).sum()))
    print(f"Coûts fictifs : {ref.Total_Cost.sum():.2f} USD")
    print(f"Capital final fictif : {ref.Equity.iloc[-1]:.2f} USD")
    print("Aucune écriture. Aucune séance officielle ajoutée.")


if __name__ == "__main__":
    main()

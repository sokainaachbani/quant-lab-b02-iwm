"""B02 IWM. À placer à la racine du projet, au même niveau que src.
python d06_test_final.py --check    : rejoue uniquement la validation
python d06_test_final.py --test     : validation puis évaluation réservée
Aucun appel au traitement quotidien, aucun réentraînement ni téléchargement.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "backtest_test"
SPLITS = ROOT / "data" / "processed" / "econometric_splits"
CAPITAL = 100000.0


def check(condition, why):
    if not condition:
        raise ValueError(why)


def prices(split):
    f = SPLITS / (split + ".csv")
    x = pd.read_csv(f)
    check({"Date", "IWM_Open", "IWM_Close"} <= set(x),
          f"{f.name} doit contenir Date, IWM_Open, IWM_Close. Colonnes : {list(x)}")
    x["Date"] = pd.to_datetime(x["Date"], errors="raise")
    x = x.set_index("Date")[["IWM_Open", "IWM_Close"]].astype(float)
    check(x.index.is_monotonic_increasing and x.index.is_unique and not x.index.hasnans
          and len(x) > 1 and np.isfinite(x.values).all() and (x.values > 0).all(),
          f"Dates ou prix invalides dans {f}.")
    return x


def prepare(pred, px):
    check(pred.index.equals(px.index[:-1]) and
          pd.DatetimeIndex(pred["Target_Date"]).equals(px.index[1:]),
          "Les décisions et les exécutions ne coïncident pas avec les séances.")
    x = pred[["Target_Date", "Prevision", "Sigma", "Regime"]].copy()
    x["Prevision_simple"] = np.expm1(x.Prevision)
    x["Close_t"] = px.IWM_Close.iloc[:-1].to_numpy()
    x["Open_t1"] = px.IWM_Open.iloc[1:].to_numpy()
    x["Close_t1"] = px.IWM_Close.iloc[1:].to_numpy()
    check(np.isfinite(x.select_dtypes("number").values).all() and (x.Sigma > 0).all()
          and x.Regime.isin(["High", "Low"]).all(), "Prévision, régime ou sigma invalide.")
    return x.rename_axis("Date").reset_index()


def hold(prediction, sigma, weight):
    return dict(Signal="BUY" if weight == 0 else "HOLD",
                Target_Weight=1.0 if weight == 0 else weight, Reason="Buy & Hold")


def cash(prediction, sigma, weight):
    return dict(Signal="CASH", Target_Weight=0.0, Reason="Cash")


def simulate(x, name, cost):
    from src.backtest import run_backtest
    kwargs = {} if name == "RF + GARCH" else {"strategy": hold if name == "Buy & Hold" else cash}
    j = run_backtest(x, cost_multiplier=cost, **kwargs)
    check(len(j) == len(x) and not j.isna().any().any() and (j.Cash >= 0).all()
          and (j.Shares >= 0).all() and j.Exposure_Open.between(0, 1).all()
          and j.Exposure_Close.between(0, 1).all(), f"Journal incohérent pour {name}.")
    np.testing.assert_allclose(j.Equity, CAPITAL + j.Net_PnL.cumsum(), atol=1e-6, rtol=1e-10)
    np.testing.assert_allclose(j.Total_Cost, j.Notional * .001 * cost, atol=1e-7)
    return j


def stats(j):
    r = j.Net_Return.to_numpy()
    n = len(r)
    vol = r.std(ddof=1) if n > 1 else np.nan
    curve = np.r_[1., np.cumprod(1 + r)]
    s = dict(Seances=n, Rendement_pct=100*(curve[-1]-1),
             Annualise_pct=100*(curve[-1]**(252/n)-1), Volatilite_pct=100*vol*np.sqrt(252),
             Sharpe=r.mean()/vol*np.sqrt(252) if vol > 0 else np.nan,
             Drawdown_pct=100*(curve/np.maximum.accumulate(curve)-1).min(),
             Pire_jour_pct=100*r.min(), Transactions=int(j.Quantity.ne(0).sum()),
             Turnover_cumule=j.Turnover.sum(), Turnover_moyen_pct=100*j.Turnover.mean(),
             Exposition_moyenne_pct=100*j.Exposure_Open.mean(), Frais_USD=j.Fees.sum(),
             Glissement_USD=j.Slippage.sum(), Couts_USD=j.Total_Cost.sum(),
             Nuit_USD=j.PnL_Overnight.sum(), Seance_USD=j.PnL_Intraday.sum(),
             Gain_net_USD=j.Net_PnL.sum())
    losses = np.sort(-r)[::-1]
    for q in (95, 99):
        mass = n*(100-q)/100
        k = int(mass)
        s[f"VaR{q}_pct"] = 100*losses[k]
        s[f"ES{q}_pct"] = 100*(losses[:k].sum()+(mass-k)*losses[k])/mass
    return s


def validate():
    from src import features as fe, paper_forecast as pf
    frozen, model, params, ref = pf.load_inputs()
    pf.verify_d05(model, params, ref)
    train = pd.read_csv(ROOT/"data/processed/ml_splits/train_features.csv",
                        usecols=["IWM_Vol_20"])
    threshold = float(train.IWM_Vol_20.median())
    check(np.isfinite(threshold) and threshold > 0, "Seuil du Train invalide.")
    a, b = [fe.load_split(SPLITS/(s+".csv"), s) for s in ("train", "validation")]
    check(a.Date.max() < b.Date.min(), "Train et Validation se chevauchent.")
    past = pd.concat([a, b], ignore_index=True)
    panel = fe.create_features(past).set_index("Date")
    regime = np.where(panel.loc[ref.index, "IWM_Vol_20"] > threshold, "High", "Low")
    check(np.array_equal(regime, ref.Regime.to_numpy()), "Régimes différents du D05.")
    x = prepare(ref, prices("validation"))
    rows = []
    for name, expected in [("RF + GARCH", 103873.11), ("Buy & Hold", 129799.47), ("Cash", CAPITAL)]:
        j = simulate(x, name, 1)
        check(abs(j.Equity.iloc[-1]-expected) < .02,
              f"Validation différente pour {name} : {j.Equity.iloc[-1]:.2f} USD.")
        if name == "RF + GARCH":
            check(j.Quantity.ne(0).sum() == 49 and len(j) == 501,
                  "Validation différente des 501 décisions et 49 transactions documentées.")
        rows.append(dict(Periode="Validation", Strategie=name, Capital_USD=j.Equity.iloc[-1],
                         **stats(j)))
    print("[OK] Validation : 501 décisions, 49 transactions RF + GARCH, 103 873,11 USD.")
    return past, model, params, ref, threshold, frozen, rows


def test_data(past, model, params, ref, threshold):
    from src import features as fe, paper_forecast as pf
    import pandas_market_calendars as mcal
    px = prices("test")
    check(px.index[0] > past.Date.max() and px.index[0].year == 2025
          and px.index[-1].year == 2026, "Période Test différente du découpage B02.")
    calendar = mcal.get_calendar("NYSE").valid_days(past.Date.max(), px.index[-1])
    check(pd.DatetimeIndex(calendar).tz_localize(None)[1:].equals(px.index),
          "Séances manquantes ou inattendues entre Validation et Test.")
    t = fe.load_split(SPLITS/"test.csv", "test")
    check(pd.DatetimeIndex(t.Date).equals(px.index), "Dates Test incohérentes.")
    np.testing.assert_allclose(t.IWM_Return.iloc[1:], np.diff(np.log(px.IWM_Close)),
                               atol=1e-8, rtol=1e-6, err_msg="Prix et rendements non alignés.")
    data = pd.concat([past, t], ignore_index=True)
    fe.validate_chronological_splits(data)
    cols = fe.get_feature_columns()
    # La décision du 31/12/2024 sert uniquement à actualiser GARCH à la frontière.
    # Les seules entrées du RF sont les 30 variables contemporaines ou retardées.
    panel = fe.create_features(data).set_index("Date")[cols]
    path = panel.loc[(panel.index > ref.index[-1]) & (panel.index < px.index[-1])]
    check(path.index[0] == ref.Target_Date.iloc[-1] and path.index[1:].equals(px.index[:-1])
          and np.isfinite(path.values).all(), "Historique de raccordement GARCH incomplet.")
    f = ROOT/"data/processed/ml_splits/test_features.csv"
    if f.is_file():
        original = pd.read_csv(f, usecols=["Date", "Target_Date", *cols],
                               parse_dates=["Date", "Target_Date"]).set_index("Date")
        check(original.index.equals(px.index[:-1]) and
              pd.DatetimeIndex(original.Target_Date).equals(px.index[1:]),
              "Dates différentes du découpage Test du D05.")
        np.testing.assert_allclose(path.iloc[1:], original[cols], rtol=1e-7, atol=1e-10)
    elif len(px)-1 != 458:
        raise ValueError("Le découpage diffère des 458 observations annoncées dans le D05.")
    pred = pf.forecast_path(path, model, params, ref.iloc[-1]).iloc[1:].copy()
    pred["Target_Date"] = px.index[1:]
    pred["Regime"] = np.where(path.IWM_Vol_20.iloc[1:] > threshold, "High", "Low")
    return prepare(pred, px)


def save(x, validation, threshold, frozen):
    total, regimes, annual, journals = [], [], [], []
    files = {"backtest_test.csv": x}
    for mult in (1, 2):
        for name in ("RF + GARCH", "Buy & Hold", "Cash"):
            j = simulate(x, name, mult)
            info = dict(Strategie=name, Cout_x=mult)
            total.append(dict(**info, Capital_USD=j.Equity.iloc[-1], **stats(j)))
            journals.append(j.assign(**info))
            if mult == 1 and name == "RF + GARCH":
                files["journal_test.csv"] = j
                files["trades_test.csv"] = j.loc[j.Quantity.ne(0)]
            for label, group in j.groupby("Regime"):
                regimes.append(dict(**info, Regime=label, **stats(group)))
            for yr, group in j.groupby(j.Target_Date.dt.year):
                annual.append(dict(**info, Annee=yr, **stats(group)))
    tables = pd.DataFrame(total)
    comp = pd.concat([pd.DataFrame(validation), tables[tables.Cout_x == 1].drop(
        columns="Cout_x").assign(Periode="Test")], ignore_index=True)
    files.update({"comparaison_validation_test.csv": comp, "performance_test.csv": tables,
                  "regimes_test.csv": pd.DataFrame(regimes), "annees_test.csv": pd.DataFrame(annual),
                  "journaux_scenarios_test.csv": pd.concat(journals, ignore_index=True)})
    meta = dict(date_utc=datetime.now(timezone.utc).isoformat(), gel=frozen["frozen_at_utc"],
                version=frozen["config"]["version"], seuil_regime_train=threshold,
                premiere_decision=str(x.Date.min().date()), derniere_cloture=str(x.Target_Date.max().date()),
                observations=len(x), capital_initial=CAPITAL, taux_sans_risque=0)
    def pct(v):
        return f"{v:.2f}".replace(".", ",") + " %"
    def line(row):
        return (f"| {row.Periode} | {row.Strategie} | {pct(row.Rendement_pct)} | "
                f"{pct(row.Drawdown_pct)} | {int(row.Transactions)} |")
    report = ["## Évaluation finale sur Test", "",
              f"Nous avons appliqué la stratégie gelée {meta['version']} aux {len(x)} décisions "
              f"du jeu de test, de la première décision du {meta['premiere_decision']} "
              f"à la clôture du {meta['derniere_cloture']}. Chaque portefeuille démarre "
              "avec 100 000 USD en liquidités. Les ordres sont simulés à l’ouverture suivante.",
              "", "| Période | Stratégie | Rendement net cumulé | Drawdown maximal | Transactions |",
              "|---|---|---:|---:|---:|", *[line(r) for r in comp.itertuples()], "",
              "Les périodes ont des durées différentes. Le tableau comparatif CSV fournit "
              "également les rendements annualisés, la volatilité et le ratio de Sharpe.", ""]
    for row in regimes:
        if row["Strategie"] == "RF + GARCH" and row["Cout_x"] == 1:
            report.append(f"- En régime {row['Regime']} sur Test, le rendement net cumulé "
                          f"atteint {pct(row['Rendement_pct'])} sur {row['Seances']} séances. "
                          f"Le turnover journalier moyen est de {pct(row['Turnover_moyen_pct'])}.")
    report += ["", "À coûts doublés, le rendement net cumulé de RF + GARCH sur Test "
               f"est de {pct(total[3]['Rendement_pct'])}. Le seuil d’achat reste de 0,20 %."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        staging = Path(temp)/"resultats"
        staging.mkdir()
        for filename, frame in files.items():
            frame.to_csv(staging/filename, index=False, encoding="utf-8-sig")
        (staging/"resume_test.md").write_text("\n".join(report)+"\n", encoding="utf-8")
        (staging/"protocole.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        check(not OUT.exists(), "Un résultat existe déjà.")
        staging.rename(OUT)
    print("[OK] Résultats enregistrés dans", OUT)
    print("\n".join(report))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    opts = args.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--test", action="store_true")
    run = args.parse_args()
    check((ROOT/"src"/"backtest.py").is_file(), "Placer le script à côté du dossier src.")
    if run.test:
        check(not OUT.exists(), f"Résultats déjà présents, aucun écrasement : {OUT}")
    past, model, params, ref, threshold, frozen, rows = validate()
    if run.check:
        print("[OK] Contrôle terminé sans ouvrir le jeu Test. Aucune écriture de résultats.")
        return
    x = test_data(past, model, params, ref, threshold)
    save(x, rows, threshold, frozen)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ARRÊT] {type(exc).__name__} : {exc}", file=sys.stderr)
        sys.exit(1)
"""B02 D08, étape 4. Prévision après clôture, sans ordre ni argent réel.

Depuis la racine du projet : python -m src.paper_forecast
Les fichiers d'initialisation sont séparés des prévisions prospectives.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import sklearn

from src import features as fe
from src.freeze_paper import build_config
from src.paper_data import closed_sessions, read_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paper_trading"
OUT = ROOT / "reports" / "paper_trading"
RISK = ROOT / "reports" / "risk_ml"
ML = ROOT / "data" / "processed" / "ml_splits"
CONFIG = ROOT / "configs" / "paper_trading.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs():
    frozen = read_json(CONFIG)
    cfg = frozen["config"]
    check(cfg == build_config(), "Écart avec le gel D08.")
    check(cfg["mode"] == "paper_only", "Mode de simulation obligatoire.")
    check(sklearn.__version__ == frozen.get("sklearn_version", "1.9.1"),
          "Vérifier la version de scikit-learn dans .venv-d08.")
    cols = fe.get_feature_columns()
    check(len(cols) == len(set(cols)) == 30 and cols == cfg.get("features", cols),
          "Colonnes D05 incompatibles avec le gel.")
    check(cfg.get("standardize", False) is False, "RF attend les variables originales.")

    manifest = read_json(ROOT / "models/optimized/frozen_models_manifest.json")
    rf = manifest["models"]["random_forest"]
    path = ROOT / rf["file"]
    check(sha(path) == rf["sha256"], "Empreinte RF incorrecte.")
    model = joblib.load(path)
    check(model.n_features_in_ == 30 and list(getattr(model, "feature_names_in_", cols)) == cols,
          "Ordre des variables incompatible avec le modèle.")

    params = pd.read_csv(RISK / "parametres_train.csv")
    rows = params[(params.Modele == "random_forest") & (params.Risque == "GARCH(1,1)")]
    check(len(rows) == 1, "Ligne GARCH du RF manquante ou ambiguë.")
    p = rows.iloc[0]
    ref = pd.read_csv(RISK / "B02_RF_GARCH_validation.csv",
                      parse_dates=["Date", "Target_Date"]).set_index("Date")
    check(len(ref) == 501 and ref.index.is_unique and ref.index.is_monotonic_increasing
          and ref.index[-1] == pd.Timestamp("2024-12-30")
          and ref.Target_Date.iloc[-1] == pd.Timestamp("2024-12-31")
          and pd.DatetimeIndex(ref.Target_Date.iloc[:-1]).equals(ref.index[1:]),
          "Chronologie de référence D05 incorrecte.")
    return frozen, model, p, ref


def make_panel(folder, end):
    """Une seule source pour les deux prix. Aucune cible transmise au RF."""
    prices = {}
    for ticker in ("IWM", "SPY"):
        x = pd.read_csv(folder / f"{ticker}.csv", usecols=["Date", "Close"],
                        parse_dates=["Date"]).set_index("Date")["Close"]
        check(x.index.is_unique and x.index.is_monotonic_increasing,
              f"Dates incorrectes pour {ticker}.")
        prices[ticker] = x.loc[:end]
    check(prices["IWM"].index.equals(prices["SPY"].index), "Dates IWM/SPY différentes.")
    close = pd.DataFrame(prices)
    check(len(close) >= 21 and close.index[-1] == end and
          np.isfinite(close.to_numpy()).all() and (close > 0).all().all(),
          "Cours de clôture incomplets ou invalides.")
    returns = np.log(close / close.shift(1)).iloc[1:].add_suffix("_Return")
    # create_features attend Split pour créer Target_Split. On exclut les 3 cibles
    # avant tout contrôle de NaN, sinon la dernière séance disparaîtrait.
    data = returns.reset_index().assign(Split="paper")
    panel = fe.create_features(data).set_index("Date")[fe.get_feature_columns()]
    panel = panel.iloc[19:]  # 20 rendements nécessitent 21 clôtures
    check(panel.index[-1] == end and np.isfinite(panel.to_numpy()).all(),
          "Dernière séance absente ou variable non finie.")
    return panel


def forecast_path(panel, model, p, previous):
    """previous contient mu et sigma prévus à la clôture précédente."""
    mu_prev = float(previous["Prevision"])
    h = (100 * float(previous["Sigma"])) ** 2
    check(h > 0 and float(previous["Sigma"]) > 0, "Sigma initial incorrect.")
    mu = np.asarray(model.predict(panel), dtype=float).reshape(-1)
    check(len(mu) == len(panel) and np.isfinite(mu).all(), "Prévisions RF invalides.")
    sigmas = []
    for r_today, mu_today in zip(panel["IWM_Return_Current"], mu):
        error = r_today - mu_prev
        h = p.Omega_pct2 + p.Alpha * (100 * error) ** 2 + p.Beta * h
        check(np.isfinite(h) and h > 0, "Variance GARCH invalide.")
        sigmas.append(np.sqrt(h) / 100)
        mu_prev = mu_today
    return pd.DataFrame({"Prevision": mu, "Sigma": sigmas}, index=panel.index)


def verify_d05(model, p, ref):
    # Les anciens cours ajustés restent séparés des téléchargements récents.
    panel = make_panel(ROOT / "data/raw", ref.index[-1]).loc[ref.index]
    original = pd.read_csv(ML / "validation_features.csv", parse_dates=["Date"],
                           usecols=["Date", *panel.columns]).set_index("Date")
    check(original.index.equals(ref.index), "Dates de validation différentes.")
    np.testing.assert_allclose(panel, original[panel.columns], rtol=1e-7, atol=1e-10,
                               err_msg="Les variables reconstruites diffèrent du D05.")
    np.testing.assert_allclose(model.predict(panel), ref.Prevision, rtol=1e-7, atol=1e-10,
                               err_msg="Écart de prévision RF sur Validation.")
    replay = forecast_path(panel.iloc[1:], model, p, ref.iloc[0])
    np.testing.assert_allclose(replay.Sigma, ref.Sigma.iloc[1:], rtol=1e-7, atol=1e-10,
                               err_msg="Écart de volatilité sur Validation.")
    print("[OK] D05 : 501 x 30 variables, 501 prévisions RF, 500 mises à jour GARCH.")


def load_snapshot(frozen):
    meta = read_json(DATA / "metadata.json")
    folder = DATA / meta["snapshot"]
    freeze = pd.Timestamp(frozen["frozen_at_utc"])
    acquired = pd.Timestamp(meta["acquired_utc"])
    check(meta == read_json(folder / "metadata.json") and
          pd.Timestamp(meta["frozen_at_utc"]) == freeze and meta["auto_adjust"] is True
          and meta["interval"] == "1d" and meta["calendar"] == "NYSE"
          and freeze <= acquired <= pd.Timestamp.now(tz="UTC"),
          "Métadonnées de collecte incohérentes.")
    for ticker in ("IWM", "SPY"):
        check(sha(folder / f"{ticker}.csv") == meta["sha256"][ticker],
              f"Empreinte incorrecte pour {ticker}.")
    sessions = closed_sessions(acquired)
    end = pd.Timestamp(meta["last_date"])
    check(len(sessions) == meta["rows"] and sessions.index[-1] == end,
          "Collecte incomplète. Relancer src.paper_data.")
    panel = make_panel(folder, end)
    check(panel.index.equals(sessions.index[20:]), "Séances manquantes ou inattendues.")
    return meta, panel, sessions.iloc[-1].market_open > freeze


def next_session(day):
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(day + pd.Timedelta(days=1)).date(),
        end_date=(day + pd.Timedelta(days=15)).date())
    check(not schedule.empty, "Prochaine ouverture NYSE introuvable.")
    return schedule.index[0], schedule.market_open.iloc[0]


def main():
    print("D08 - ÉTAPE 4 - RANDOM FOREST + GARCH(1,1)")
    frozen, model, p, ref = load_inputs()
    verify_d05(model, p, ref)
    meta, panel, after_freeze = load_snapshot(frozen)
    day = panel.index[-1]
    target, opening = next_session(day)
    folder = OUT / ("forecasts" if after_freeze else "initialisation")
    output = folder / f"{day.date()}.json"
    if output.exists():
        saved = read_json(output)
        check(saved["config_sha256"] == sha(CONFIG) and saved["Date"] == str(day.date()),
              "Prévision existante incompatible avec le gel.")
        print("Prévision déjà archivée, laissée intacte :", output)
        return

    # Première utilisation : reprendre la dernière prévision D05. Ensuite,
    # conserver l'erreur calculée avec la prévision réellement archivée la veille.
    previous = ref.iloc[-1]
    anchor = ref.index[-1]
    live = OUT / "forecasts"
    if live.exists():
        files = sorted(live.glob("????-??-??.json"))
        if files:
            previous = read_json(files[-1])
            anchor = pd.Timestamp(previous["Date"])
            check(anchor < day and previous["config_sha256"] == sha(CONFIG)
                  and previous["status"] == "FORECAST_ONLY",
                  "Historique des prévisions incohérent.")
    path = panel.loc[panel.index > anchor]
    check(anchor in panel.index and not path.empty and
          path.index[0] == pd.Timestamp(previous["Target_Date"]),
          "Raccordement GARCH impossible.")
    result = forecast_path(path, model, p, previous).iloc[-1]
    stamp = pd.Timestamp.now(tz="UTC")
    if after_freeze:
        check(stamp < opening, "Ouverture suivante déjà passée. Aucun rattrapage antidaté.")
    record = {
        "status": "FORECAST_ONLY" if after_freeze else "INITIALISATION",
        "mode": "paper_only", "Date": str(day.date()), "Target_Date": str(target.date()),
        "computed_at_utc": stamp.isoformat(), "next_open_utc": opening.isoformat(),
        "snapshot": meta["snapshot"], "acquired_utc": meta["acquired_utc"],
        "snapshot_sha256": meta["sha256"], "config_sha256": sha(CONFIG),
        "anchor_date": str(anchor.date()), "updates": len(path),
        "Prevision": float(result.Prevision),
        "Prevision_simple": float(np.expm1(result.Prevision)),
        "Sigma": float(result.Sigma), "features": panel.iloc[-1].to_dict()
    }
    folder.mkdir(exist_ok=True, parents=True)
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print("Statut :", record["status"])
    print("Dernière clôture :", day.date(), "| Prochaine séance :", target.date())
    print("Variables :", panel.shape[1], "| Mises à jour GARCH :", len(path))
    print(f"Prévision log : {result.Prevision:.8f}")
    print(f"Prévision simple : {record['Prevision_simple']:.5%}")
    print(f"Volatilité journalière : {result.Sigma:.5%}")
    print("Aucun signal ni ordre. Aucune séance ajoutée au journal.")
    print("Archive :", output)


if __name__ == "__main__":
    main()
"""B02 IWM - D08, étape 7. Lancement manuel depuis la racine.

python -m src.paper_daily --check   # contrôles locaux, aucune écriture métier
python -m src.paper_daily           # traiter au plus une clôture admissible

Le prix d'ouverture de t sert à simuler l'ordre décidé à t-1. Le signal
produit après la clôture de t est réservé à l'ouverture suivante.
Aucune date imposée par l'utilisateur et aucune connexion à un courtier.
"""

import argparse
import sqlite3
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import pandas_market_calendars as mcal

from src import paper, paper_data, paper_forecast, paper_state


def _local_time(stamp):
    try:
        return stamp.tz_convert(ZoneInfo("Africa/Casablanca")).strftime("%Y-%m-%d %H:%M")
    except ZoneInfoNotFoundError:
        return stamp.tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")


def _schedule(now, frozen_at):
    """Même délai de publication de 30 min que paper_data.closed_sessions."""
    calendar = mcal.get_calendar("NYSE")
    cal = calendar.schedule(start_date=(now - pd.Timedelta(days=20)).date(),
                            end_date=(now + pd.Timedelta(days=30)).date())
    cal["ready"] = cal["market_close"] + pd.Timedelta(minutes=30)
    cal["deadline"] = cal["market_open"].shift(-1)
    cal = cal.loc[(cal.market_open > frozen_at) & cal.deadline.notna()].copy()
    cal["day"] = cal.index.strftime("%Y-%m-%d")
    return cal


def _plan(now, frozen, state):
    freeze = paper._utc(frozen["frozen_at_utc"])
    paper.require(now >= freeze, "Horloge antérieure au gel D08.")
    cal = _schedule(now, freeze)
    previous = state["Date"]
    if previous is not None:
        paper.require(previous <= str(now.date()), "Date du portefeuille dans le futur.")
        cal = cal.loc[cal.day > previous]
        paper.require(not cal.empty and cal.iloc[0].day == state["Decision"]["Target_Date"],
                      "Décision en attente hors calendrier. Contrôler le journal.")
        if now >= cal.iloc[0].deadline:
            raise ValueError(f"Fenêtre dépassée pour le {cal.iloc[0].day}. "
                             "Séance manquante : arrêt sans rattrapage ni remise à zéro.")
    else:
        # Un premier démarrage tardif n'autorise aucune décision rétroactive.
        cal = cal.loc[cal.deadline > now]
    paper.require(not cal.empty, "Calendrier NYSE indisponible.")
    return cal


def _check_archives(state):
    """Vérifier les prévisions qui alimentent la récursion GARCH."""
    with paper_state._database() as con:
        latest, rows, _ = paper_state._read(con)
    paper.require(latest == state, "Portefeuille modifié par une autre exécution. Relancer.")
    for row in rows:
        path = paper.FORECASTS / (row["Date"] + ".json")
        paper.require(path.is_file() and paper.digest(path) == row["forecast_sha256"],
                      f"Prévision absente ou modifiée pour le {row['Date']}.")
    return {row["Date"] for row in rows}


def _export():
    try:
        saved = paper_state.export_reports()
    except OSError as exc:
        raise RuntimeError(
            "La base reste la référence. Fermer le CSV ou le JSON s'il est ouvert, "
            "puis relancer uniquement python -m src.paper_state --export. "
            f"Détail : {exc}") from exc
    print("[OK] Exports :", paper_state.OUT / paper_state.STATE_NAME,
          "et", paper_state.OUT / paper_state.JOURNAL_NAME)
    return saved


def _print_schedule(cal, count):
    print("Horaires prévus à Casablanca (sauf mention UTC).")
    print("Séance      | Disponible après clôture | Décider avant l'ouverture du")
    for x in cal.head(count).itertuples():
        print(f"{x.day}  | {_local_time(x.ready):24} | {_local_time(x.deadline)}")


def run_daily(*, check_only=False):
    """Contrôler la date de marché réelle. Ne jamais enregistrer une initialisation."""
    print("D08 - ÉTAPE 7 - IWM - SIMULATION UNIQUEMENT")
    frozen = paper.frozen_config(verbose=True)
    paper.require(frozen["config"] == paper_data.build_config(),
                  "La configuration du projet diffère du gel D08.")
    state = paper_state.load_state()
    archived = _check_archives(state)
    if check_only:
        _, model, params, ref = paper_forecast.load_inputs()
        paper_forecast.verify_d05(model, params, ref)
    now = pd.Timestamp.now(tz="UTC")
    cal = _plan(now, frozen, state)
    first = cal.iloc[0]
    day = first.day
    minimum = frozen["config"]["minimum_sessions"]
    future_files = {f.stem for f in paper.FORECASTS.glob("????-??-??.json")} - archived
    paper.require(not (future_files - {day}),
                  "Prévision non enregistrée hors de la séance attendue. Vérifier les archives.")
    print("Heure du contrôle :", _local_time(now))
    print(f"Portefeuille : {state['Equity']:.2f} USD fictifs | Parts : {state['Shares']}")
    print(f"Séances enregistrées : {state['Sessions']} / {minimum}")
    _print_schedule(cal, max(1, minimum - state["Sessions"]))
    eligible = first.ready <= now < first.deadline
    if check_only:
        print("[OK] Contrôle local terminé. Aucune collecte et aucune séance ajoutée.")
        print("Séance disponible." if eligible else "En attente de la prochaine clôture admissible.")
        return "CHECK"
    if not eligible:
        print("Aucune nouvelle séance à traiter. Aucun ordre ni écriture.")
        print("Prochain lancement à partir du", _local_time(first.ready))
        return "WAIT"

    print("Séance à traiter :", day)
    path = paper.FORECASTS / f"{day}.json"
    if not path.exists():
        paper_data.main()
        meta = paper.read_json(paper_data.OUT / "metadata.json")
        paper.require(meta["last_date"] == day, "La collecte ne correspond pas à la séance attendue.")
        paper.require(pd.Timestamp.now(tz="UTC") < first.deadline,
                      "Ouverture suivante atteinte pendant la collecte. Arrêt.")
        paper_forecast.main()
    else:
        print("Reprise avec la prévision déjà archivée pour cette clôture.")

    # process_session contrôle aussi les horaires, les cours et la provenance.
    f = paper.read_json(path)
    paper.require(f["Date"] == day and f["status"] == "FORECAST_ONLY"
                  and f["mode"] == "paper_only" and f["config_sha256"] == state["config_sha256"]
                  and paper._utc(f["acquired_utc"]) >= first.ready
                  and paper._utc(f["next_open_utc"]) == first.deadline,
                  "Archive de prévision non admissible pour cette séance.")
    if state["Date"] is not None:
        paper.require(f["anchor_date"] == state["Date"] and f["updates"] == 1,
                      "Raccordement GARCH incohérent avec la dernière séance enregistrée.")

    new, row, added = paper_state.record_session(day)
    print("[OK] Séance enregistrée." if added else "[OK] Séance déjà enregistrée.")
    print(f"Ouverture du {day} : {row['Trade']} | Quantité signée : {row['Quantity']}")
    print(f"Coûts : {row['Total_Cost']:.2f} USD | Capital : {row['Equity']:.2f} USD")
    print(f"Prévision simple : {row['Prevision_simple']:.5%} | Sigma : {row['Sigma']:.5%}")
    print(f"Signal de clôture pour le {row['Target_Date']} : {row['Signal']}")
    print("Motif :", row["Reason"])
    print(f"Exposition cible : {row['Target_Weight']:.2%}")
    print(f"Séances enregistrées : {new['Sessions']} / {minimum}")
    _export()
    if new["Sessions"] >= minimum:
        print("Minimum de séances atteint. Vérifier les preuves et la dernière décision en attente.")
    return "RECORDED" if added else "ALREADY_RECORDED"


def main():
    parser = argparse.ArgumentParser(description="IWM - suivi quotidien du portefeuille fictif")
    parser.add_argument("--check", action="store_true",
                        help="Contrôles locaux et calendrier uniquement, sans collecte ni ordre.")
    args = parser.parse_args()
    try:
        run_daily(check_only=args.check)
    except (ValueError, RuntimeError, OSError, KeyError, sqlite3.Error, AssertionError) as exc:
        parser.exit(1, f"Arrêt D08 : {exc}\nContrôler l'état avec python -m src.paper_state --status.\n")


if __name__ == "__main__":
    main()

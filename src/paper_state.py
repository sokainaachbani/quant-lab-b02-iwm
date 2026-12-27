"""B02 IWM · D08, étape 6. Portefeuille virtuel et journal persistants.

Depuis la racine du dépôt :
    python -m src.paper_state --init
    python -m src.paper_state --status
    python -m src.paper_state --export

Ces commandes ne traitent aucune séance. À l'étape 7, appeler
record_session("AAAA-MM-JJ") après la collecte et la prévision de clôture.
Tout est local, sans courtier. Il n'existe pas de commande de remise à zéro.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from src import paper

DB = paper.ROOT / "data" / "paper_trading" / "portfolio.sqlite3"
OUT = paper.ROOT / "reports" / "paper_trading"
STATE_NAME = "portfolio_state.json"
JOURNAL_NAME = "journal.csv"
FIELDS = (
    "Date", "Open", "Close", "Previous_Date", "Previous_Signal", "Trade",
    "Quantity", "Shares", "Cash", "Notional", "Fees", "Slippage", "Total_Cost",
    "Turnover", "Exposure_Open", "Exposure_Close", "PnL_Overnight",
    "PnL_Intraday", "Net_PnL", "Equity", "Net_Return", "Drawdown",
    "Signal", "Target_Date", "Target_Weight", "Risk_Weight", "Reason",
    "Prevision", "Prevision_simple", "Sigma", "computed_at_utc", "decision_utc",
    "mode", "config_sha256", "snapshot", "forecast_sha256"
)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextmanager
def _database(*, write=False, create=False):
    """Une seule transaction par opération. Aucun fichier créé par une lecture."""
    if not create and not DB.is_file():
        raise FileNotFoundError("Portefeuille absent. Pour le premier démarrage, utiliser --init.")
    mode = "rwc" if create else ("rw" if write else "ro")
    uri = DB.resolve().as_uri() + "?mode=" + mode
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)) as con:
        if write:
            con.execute("PRAGMA synchronous=FULL")
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise


def _append(con, state, row, previous_hash):
    # La décision à exécuter à la prochaine ouverture appartient à l'état.
    # L'état et la ligne du jour sont indissociables, même après une interruption.
    payload = _json({"state": state, "row": row, "previous": previous_hash,
                     "saved_utc": datetime.now(timezone.utc).isoformat()})
    con.execute("INSERT INTO portfolio (seq, day, payload, checksum) VALUES (?, ?, ?, ?)",
                (state["Sessions"], state["Date"], payload, _hash(payload)))


def _read(con):
    """Relire les écritures et vérifier la continuité et les calculs du D06."""
    initial = paper.initial_state()
    state, previous_hash, rows = None, None, []
    for index, (seq, day, payload, checksum) in enumerate(con.execute(
            "SELECT seq, day, payload, checksum FROM portfolio ORDER BY seq")):
        paper.require(seq == index and checksum == _hash(payload),
                      f"Écriture {index} altérée ou manquante.")
        item = json.loads(payload)
        current, row = item["state"], item["row"]
        paper.require(item["previous"] == previous_hash and current["Date"] == day
                      and current["Sessions"] == seq, "Historique du portefeuille incohérent.")
        if seq == 0:
            paper.require(current == initial and row is None,
                          "État initial ou configuration gelée différente.")
        else:
            paper.require(row["Date"] == day and row["mode"] == "paper_only"
                          and row["config_sha256"] == initial["config_sha256"],
                          f"Journal ou configuration incohérente le {day}.")
            # Contrôle purement comptable : aucune prévision ni décision redatée.
            expected, calc = paper._step(
                state, day, row["Target_Date"], row["Open"], row["Close"],
                row["Prevision_simple"], row["Sigma"])
            expected["Decision"]["decision_utc"] = row["decision_utc"]
            paper.require(expected == current and all(row[k] == v for k, v in calc.items()),
                          f"Écart avec les règles D06 le {day}.")
            rows.append(row)
        state, previous_hash = current, checksum
    paper.require(state is not None, "État initial manquant. Ne pas réinitialiser le portefeuille.")
    return state, rows, previous_hash


def initialize():
    """Créer une seule fois, ou relire sans jamais écraser une position."""
    state = paper.initial_state()
    DB.parent.mkdir(parents=True, exist_ok=True)
    existed = DB.exists()
    if not existed and any((OUT / name).exists() for name in (STATE_NAME, JOURNAL_NAME)):
        raise ValueError("Base absente mais exports présents. Vérifier la sauvegarde avant de continuer.")
    with _database(write=True, create=not existed) as con:
        present = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='portfolio'").fetchone()
        if present:
            return _read(con)[0], False
        paper.require(not existed, "Base existante non reconnue. Aucune remise à zéro.")
        con.execute("""CREATE TABLE portfolio (
            seq INTEGER PRIMARY KEY CHECK(seq >= 0),
            day TEXT UNIQUE,
            payload TEXT NOT NULL,
            checksum TEXT NOT NULL,
            CHECK((seq = 0 AND day IS NULL) OR (seq > 0 AND day IS NOT NULL))
        )""")
        _append(con, state, None, None)
        return _read(con)[0], True


def load_state():
    """Lecture seule pour le suivi du portefeuille."""
    with _database() as con:
        return _read(con)[0]


def record_session(date_iso):
    """Étape 7. Retourne (état, ligne, ajoutée). Une relance ne rejoue pas l'ordre."""
    day = date.fromisoformat(date_iso).isoformat()
    with _database(write=True) as con:
        state, rows, last_hash = _read(con)
        if state["Date"] == day:
            last = rows[-1]
            paper.require(paper.digest(paper.FORECASTS / f"{day}.json") == last["forecast_sha256"],
                          "La prévision de la séance enregistrée a été modifiée.")
            return state, last, False
        if state["Date"] is not None:
            paper.require(day == state["Decision"]["Target_Date"],
                          "Séance hors séquence. Consulter --status avant de continuer.")
        # process_session refuse les initialisations, les dates avant gel, les
        # prévisions trop tardives et les collectes dont les empreintes diffèrent.
        new, row = paper.process_session(state, day)
        paper.require(new["Sessions"] == len(rows) + 1 and new["Date"] == row["Date"] == day,
                      "Séance incohérente. Écriture annulée.")
        _append(con, new, row, last_hash)
        saved, journal, _ = _read(con)
        return saved, journal[-1], True


def _atomic_file(path, content):
    """Écrire dans le même dossier, puis remplacer le fichier complet."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".d08_", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_reports():
    """Produire deux copies de consultation. La base reste la source de référence."""
    with _database() as con:
        state, rows, _ = _read(con)
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_file(OUT / JOURNAL_NAME, csv_buffer.getvalue().encode("utf-8-sig"))
    _atomic_file(OUT / STATE_NAME, text.encode("utf-8"))
    return state


def show(state):
    minimum = paper.frozen_config()["config"]["minimum_sessions"]
    print("Mode :", state["mode"])
    print(f"Liquidités fictives : {state['Cash']:.2f} USD")
    print("Parts IWM :", state["Shares"])
    print(f"Capital fictif : {state['Equity']:.2f} USD")
    print(f"Capital maximal : {state['Peak']:.2f} USD")
    print(f"Séances enregistrées : {state['Sessions']} / {minimum}")
    print("Dernière séance :", state["Date"] or "aucune")
    if state["Decision"] is None:
        print("Décision en attente : aucune")
    else:
        d = state["Decision"]
        print(f"Décision pour le {d['Target_Date']} : {d['Signal']} ({d['Reason']})")
    print("Base locale :", DB)


def main():
    parser = argparse.ArgumentParser(description="D08 - Portefeuille fictif IWM")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--init", action="store_true", help="Créer ou conserver le portefeuille")
    options.add_argument("--status", action="store_true", help="Vérifier et afficher l'état")
    options.add_argument("--export", action="store_true", help="Exporter le JSON et le CSV")
    args = parser.parse_args()
    print("D08 - ÉTAPE 6 - SAUVEGARDE DU PORTEFEUILLE")
    try:
        if args.init:
            state, created = initialize()
            print("[OK] Portefeuille créé." if created else "[OK] Portefeuille existant conservé.")
        elif args.export:
            state = export_reports()
            print("[OK] État exporté :", OUT / STATE_NAME)
            print("[OK] Journal exporté :", OUT / JOURNAL_NAME)
        else:
            state = load_state()
            print("[OK] État et journal cohérents.")
        show(state)
        print("Aucune séance ajoutée par cette commande.")
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        parser.exit(1, f"Contrôle D08 interrompu : {exc}\n")


if __name__ == "__main__":
    main()

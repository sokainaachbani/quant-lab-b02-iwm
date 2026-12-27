"""B02 IWM — D08. Tests hors ligne des étapes 4 à 7.
Exécuter depuis la racine : python -m pytest -q tests/test_paper_d08.py

Les cours et les prévisions des scénarios sont synthétiques. Les dates servent
à tester le calendrier du gel B02-D08-v1. Toutes les écritures utilisent
tmp_path. Les modèles, la configuration et le code du projet sont en lecture.
"""
import csv
import json
import math
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from src import paper, paper_daily, paper_data, paper_forecast, paper_state


DAYS = ("2026-12-28", "2026-12-29", "2026-12-30",
        "2026-12-31", "2027-01-04", "2027-01-05")
Timestamp = pd.Timestamp


@pytest.fixture(autouse=True)
def isolated_project(tmp_path, monkeypatch):
    """Isoler toutes les destinations avant toute création de portefeuille."""
    data = tmp_path / "data" / "paper_trading"
    reports = tmp_path / "reports" / "paper_trading"
    monkeypatch.setattr(paper_state, "DB", data / "portfolio.sqlite3")
    monkeypatch.setattr(paper_state, "OUT", reports)
    monkeypatch.setattr(paper, "SNAPSHOTS", data / "snapshots")
    monkeypatch.setattr(paper, "FORECASTS", reports / "forecasts")
    monkeypatch.setattr(paper_forecast, "DATA", data)
    monkeypatch.setattr(paper_forecast, "OUT", reports)
    monkeypatch.setattr(paper_data, "OUT", data)

    def no_download(*args, **kwargs):
        pytest.fail("Un test D08 ne doit pas contacter Yahoo Finance.")

    monkeypatch.setattr(paper_data.yf, "download", no_download)


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _fixture_day(i, prediction=0.003, sigma=0.005):
    """Créer une archive miniature exclusivement dans le répertoire de test."""
    day = DAYS[i]
    folder = paper.SNAPSHOTS / f"synthetic_{i}"
    folder.mkdir(parents=True, exist_ok=True)
    for ticker in ("IWM", "SPY"):
        prices = pd.DataFrame({
            "Date": DAYS[:i + 1],
            "Open": [100 + j for j in range(i + 1)],
            "Close": [102 + j for j in range(i + 1)],
        })
        prices.to_csv(folder / f"{ticker}.csv", index=False)
    meta = {
        "snapshot": "snapshots/" + folder.name,
        "last_date": day, "auto_adjust": True,
        "sha256": {t: paper.digest(folder / f"{t}.csv") for t in ("IWM", "SPY")},
        "acquired_utc": day + "T21:35:00Z",
        "frozen_at_utc": paper.frozen_config()["frozen_at_utc"],
    }
    _save(folder / "metadata.json", meta)
    f = {
        "Date": day, "Target_Date": DAYS[i + 1],
        "next_open_utc": DAYS[i + 1] + "T14:30:00Z",
        "computed_at_utc": day + "T21:37:00Z",
        "acquired_utc": meta["acquired_utc"], "mode": "paper_only",
        "status": "FORECAST_ONLY", "snapshot": meta["snapshot"],
        "snapshot_sha256": meta["sha256"], "config_sha256": paper.digest(paper.CONFIG),
        "Prevision": math.log1p(prediction), "Prevision_simple": prediction,
        "Sigma": sigma, "anchor_date": DAYS[i - 1] if i else "2024-12-30",
        "updates": 1 if i else 499,
    }
    path = paper.FORECASTS / f"{day}.json"
    _save(path, f)
    return path, f, folder


def _at(instant, function, *args, **kwargs):
    """L'horloge simulée n'existe que pendant cet appel de test."""
    class Clock(Timestamp):
        @classmethod
        def now(cls, tz=None):
            ts = Timestamp(instant)
            return ts.tz_convert(tz) if tz is not None else ts.tz_localize(None)

    with patch.object(pd, "Timestamp", Clock):
        return function(*args, **kwargs)


def _record(i):
    return _at(DAYS[i] + "T21:45:00Z", paper_state.record_session, DAYS[i])


def test_regles_gelees_et_demo():
    frozen = paper.frozen_config()
    assert frozen["config"]["mode"] == "paper_only"
    assert frozen["config"]["minimum_sessions"] == 5
    ref = paper.demo()
    assert ref.Equity.iloc[-1] == pytest.approx(103155.89, abs=0.005)
    assert (ref.Quantity != 0).sum() == 4
    assert not paper_state.DB.exists()


def test_aucune_cible_et_derniere_cloture_conservee(tmp_path):
    days = pd.bdate_range("2024-01-02", periods=23)
    for ticker in ("IWM", "SPY"):
        pd.DataFrame({"Date": days, "Close": [100 + i for i in range(23)]}).to_csv(
            tmp_path / f"{ticker}.csv", index=False)
    first = paper_forecast.make_panel(tmp_path, days[-2])
    full = paper_forecast.make_panel(tmp_path, days[-1])
    assert len(full.columns) == 30
    assert not {"Target", "Target_Date", "Target_Split"} & set(full.columns)
    assert full.index[-1] == days[-1]
    pd.testing.assert_frame_equal(first, full.loc[:days[-2]], check_freq=False)


def test_garch_utilise_la_prevision_precedente():
    panel = pd.DataFrame({"IWM_Return_Current": [0.01, -0.005]})
    model = SimpleNamespace(predict=lambda _: [0.003, 0.004])
    p = SimpleNamespace(Omega_pct2=0.04, Alpha=0.13, Beta=0.86)
    prev = {"Prevision": 0.002, "Sigma": 0.012}
    result = paper_forecast.forecast_path(panel, model, p, prev)
    h1 = 0.04 + 0.13 * (100 * (0.01 - 0.002)) ** 2 + 0.86 * 1.2 ** 2
    h2 = 0.04 + 0.13 * (100 * (-0.005 - 0.003)) ** 2 + 0.86 * h1
    assert result.Sigma.tolist() == pytest.approx([math.sqrt(h1) / 100, math.sqrt(h2) / 100])


def test_calendrier_utc_et_jour_ferie():
    cal = paper_daily._schedule(Timestamp("2026-12-27T16:00Z"),
                                Timestamp(paper.frozen_config()["frozen_at_utc"]))
    assert cal.day.iloc[:5].tolist() == list(DAYS[:5])
    assert cal.ready.iloc[0] == Timestamp("2026-12-28T21:30Z")
    assert cal.deadline.iloc[0] == Timestamp("2026-12-29T14:30Z")
    assert cal.deadline.iloc[3] == Timestamp("2027-01-04T14:30Z")


def test_initialisation_et_export_vide():
    initial, created = paper_state.initialize()
    assert created and initial["Sessions"] == 0 and initial["Decision"] is None
    assert initial["Cash"] == initial["Equity"] == 100000
    assert initial["Shares"] == 0
    assert paper_state.initialize() == (initial, False)
    assert paper_state.export_reports() == initial
    csv_path = paper_state.OUT / paper_state.JOURNAL_NAME
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [list(paper_state.FIELDS)]


def test_attente_ne_cree_aucune_seance():
    initial, _ = paper_state.initialize()
    for now in ("2026-12-27T16:00Z", "2026-12-28T21:29:59Z"):
        assert _at(now, paper_daily.run_daily) == "WAIT"
    assert paper_state.load_state() == initial
    assert not paper.FORECASTS.exists()


def test_seuil_strict_et_cash_sans_ordre():
    paper_state.initialize()
    _fixture_day(0, prediction=0.002)
    state, row, added = _record(0)
    assert added and state["Sessions"] == 1
    assert row["Signal"] == "CASH" and row["Reason"]
    assert row["Trade"] == "NONE" and row["Total_Cost"] == 0
    assert row["Equity"] == 100000


def test_decision_execution_frais_et_nuit():
    paper_state.initialize()
    _fixture_day(0, prediction=0.003)
    _fixture_day(1, prediction=-0.001)
    _fixture_day(2, prediction=0)
    _, day1, _ = _record(0)
    _, day2, _ = _record(1)
    _, day3, _ = _record(2)
    assert (day1["Trade"], day1["Signal"]) == ("NONE", "BUY")
    assert (day2["Trade"], day2["Signal"]) == ("BUY", "SELL")
    assert day2["Quantity"] == 989
    assert day2["Fees"] == day2["Slippage"] == pytest.approx(989 * 101 * 0.0005)
    assert day2["PnL_Overnight"] == 0 and day2["PnL_Intraday"] == 989 * 2
    assert day3["PnL_Overnight"] == -989 and day3["PnL_Intraday"] == 0
    assert day3["Trade"] == "SELL" and day3["Shares"] == 0
    for row in (day1, day2, day3):
        assert row["Cash"] >= 0 and 0 <= row["Exposure_Close"] <= 1
        assert row["Net_PnL"] == pytest.approx(
            row["PnL_Overnight"] + row["PnL_Intraday"] - row["Total_Cost"])


def test_relance_sans_double_execution():
    paper_state.initialize()
    _fixture_day(0)
    _record(0)
    _fixture_day(1)
    state, row, added = _record(1)
    assert added and row["Trade"] == "BUY"
    assert _record(1) == (state, row, False)
    assert paper_state.initialize() == (state, False)
    assert paper_state.load_state()["Sessions"] == 2


def test_initialisation_exclue_du_journal():
    initial, _ = paper_state.initialize()
    path, f, _ = _fixture_day(0)
    f["status"] = "INITIALISATION"
    _save(path, f)
    with pytest.raises(ValueError, match="admissible"):
        _record(0)
    assert paper_state.load_state() == initial


def test_decision_trop_tardive_refusee():
    initial, _ = paper_state.initialize()
    _fixture_day(0)
    with pytest.raises(ValueError, match="antidaté"):
        _at("2026-12-29T14:30:00Z", paper_state.record_session, DAYS[0])
    assert paper_state.load_state() == initial


def test_seance_manquante_bloquee():
    paper_state.initialize()
    _fixture_day(0)
    state, _, _ = _record(0)
    _fixture_day(2)
    with pytest.raises(ValueError, match="hors séquence"):
        _record(2)
    assert paper_state.load_state() == state


def test_collecte_modifiee_refusee():
    initial, _ = paper_state.initialize()
    _, _, folder = _fixture_day(0)
    (folder / "SPY.csv").write_text("donnée de test altérée", encoding="utf-8")
    with pytest.raises(ValueError, match="modifiée"):
        _record(0)
    assert paper_state.load_state() == initial


def test_archive_modifiee_detectee():
    paper_state.initialize()
    path, _, _ = _fixture_day(0)
    state, _, _ = _record(0)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="modifiée"):
        paper_daily._check_archives(state)


def test_interruption_annule_transaction(monkeypatch):
    initial, _ = paper_state.initialize()
    _fixture_day(0)
    append = paper_state._append

    def interrupted(*args):
        append(*args)
        raise RuntimeError("coupure simulée")

    monkeypatch.setattr(paper_state, "_append", interrupted)
    with pytest.raises(RuntimeError, match="coupure simulée"):
        _record(0)
    assert paper_state.load_state() == initial


def test_base_temporaire_alteree_detectee(tmp_path):
    paper_state.initialize()
    assert paper_state.DB.is_relative_to(tmp_path)
    with closing(sqlite3.connect(paper_state.DB)) as con:
        con.execute("UPDATE portfolio SET payload='{}' WHERE seq=0")
        con.commit()
    with pytest.raises(ValueError, match="altérée"):
        paper_state.load_state()


def test_cinq_seances_simulees_et_exports():
    # Reprise quotidienne à partir de prévisions artificielles déjà archivées.
    paper_state.initialize()
    for i, prediction in enumerate((0.003, -0.001, 0.0, 0.002, 0.003)):
        _fixture_day(i, prediction)
        assert _at(DAYS[i] + "T21:45Z", paper_daily.run_daily) == "RECORDED"
        assert _at(DAYS[i] + "T21:46Z", paper_daily.run_daily) == "WAIT"
        saved = paper_state.load_state()
        assert saved["Sessions"] == i + 1
        assert saved["Decision"]["Target_Date"] == DAYS[i + 1]
        assert paper.read_json(paper_state.OUT / paper_state.STATE_NAME) == saved

    with (paper_state.OUT / paper_state.JOURNAL_NAME).open(
            encoding="utf-8-sig", newline="") as stream:
        journal = list(csv.DictReader(stream))
    assert [r["Date"] for r in journal] == list(DAYS[:5])
    assert all(r["Reason"] and r["decision_utc"] and r["mode"] == "paper_only"
               for r in journal)
    assert journal[-1]["Target_Date"] == DAYS[5]
    assert float(journal[-1]["Equity"]) == pytest.approx(saved["Equity"])

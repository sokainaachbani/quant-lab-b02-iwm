"""Vérifications sur les journaux gelés et les cours archivés, sans réseau."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src import paper
from ui_b02 import evaluation_b02 as ev, prevision_iwm as prev
from ui_b02.commun import RACINE
from ui_b02.moteur import stats


def page(nom):
    a = AppTest.from_file(str(RACINE / "app.py"), default_timeout=40).run()
    next(b for b in a.button if b.label == nom).click().run()
    return a


@pytest.mark.parametrize("mult", [1, 2])
def test_scenarios(mult):
    j = ev.scenarios()
    base = j[(j.Cost_x == mult) & (j.Strategy == ev.RF)]
    assert len(base) == 458
    assert (base.Date < base.Target_Date).all()
    assert list(base[base.Quantity != 0].Quantity.iloc[:2]) == [315, -315]
    r = pd.read_csv(RACINE / ev.DOSSIER / "regimes_test.csv")
    for regime in ("High", "Low"):
        rep = r[(r.Cout_x == mult) & (r.Strategie == ev.RF) & (r.Regime == regime)].iloc[0]
        m = stats(base, regime)
        assert m["Sessions"] == rep.Seances
        assert m["Cumulative_Return_Pct"] == pytest.approx(rep.Rendement_pct)
        assert m["Avg_Daily_Turnover_Pct"] == pytest.approx(rep.Turnover_moyen_pct)


def test_navigation():
    a = page("Backtest")
    a.segmented_control(key="bt_periode").set_value("Test").run()
    assert "Autre modèle" not in a.segmented_control(key="bt_test_nav").options
    for onglet in ("Capital", "Transactions", "Coûts", "Performance", "Régimes B02"):
        a.segmented_control(key="bt_test_nav").set_value(onglet).run()
        assert not a.exception and not a.error
        assert any("+8,87 %" in e.value for e in a.get("html"))
    assert any("11,58" in t.value and "6,67" in t.value for t in a.markdown)
    a.radio[0].set_value(2).run()
    assert any("+4,88 %" in e.value for e in a.get("html"))
    a.segmented_control(key="bt_periode").set_value("Validation / Test").run()
    assert not a.error and not a.exception
    assert len(a.dataframe[0].value) == 6
    a.segmented_control(key="bt_periode").set_value("Validation").run()
    assert any("+0,98 %" in e.value for e in a.get("html"))


def test_scores():
    d = ev.scores()
    assert d["Séances"].tolist() == [458, 139, 319]
    assert d.iloc[0]["MAE RF"] == pytest.approx(0.0097600443)
    assert d.iloc[0]["MAE rendement nul"] == pytest.approx(0.0097512883)


def test_archive_et_echec_reseau(monkeypatch):
    def panne(*args, **kwargs):
        raise ValueError("Test hors ligne")

    monkeypatch.setattr(prev, "calculer", panne)
    a = page("Paper trading")
    a.segmented_control(key="mode_paper").set_value("Prévision IWM").run()
    a.button(key="maj_apercu").click().run()
    assert not a.error and not a.exception
    assert any("Actualisation impossible" in e.value for e in a.warning)
    assert any("Archive locale" in t.value for t in a.markdown)


def test_recalcul_sans_ecriture(monkeypatch):
    from src import paper_data

    f = prev._archive(prev.DOSSIER / "2026-12-28.json")
    fichiers = [RACINE / "data/paper_trading/portfolio.sqlite3", *prev.DOSSIER.parent.rglob("*")]
    avant = {p: paper.digest(p) for p in fichiers if p.is_file()}
    monkeypatch.setattr(paper_data, "download", lambda *args: pytest.fail("Accès réseau imprévu"))
    r = prev.recalculer(f)
    assert r["Target_Date"] == "2026-12-29"
    assert len(r["features"]) == 30
    assert r["Sigma"] == pytest.approx(f["Sigma"], abs=1e-12)
    assert r["Prevision_simple"] == pytest.approx(f["Prevision_simple"], abs=1e-12)
    assert all(paper.digest(p) == h for p, h in avant.items())


def test_suivi_vide(tmp_path):
    config = RACINE / "configs/paper_trading.json"
    state = tmp_path / "etat.json"
    journal = tmp_path / "journal.csv"
    state.write_text('{"Sessions":0}', encoding="utf-8")
    journal.write_text("Date,Signal,Trade,Quantity,Shares,Cash,Equity\n", encoding="utf-8")
    a = AppTest.from_string(
        f"""
from pathlib import Path
from ui_b02.vue_paper import suivi_officiel_d08
suivi_officiel_d08(Path(r"{config}"), Path(r"{state}"), Path(r"{journal}"))
""",
        default_timeout=20,
    ).run()
    assert not a.error and not a.exception
    assert any("Aucune séance clôturée" in t.value for t in a.info)


def test_actualisation_sur_reponse_yahoo_archivee(monkeypatch):
    from src import paper_data

    archive = prev._archive(prev.DOSSIER / "2026-12-28.json")
    dossier = RACINE / "data/paper_trading" / archive["snapshot"]
    appels = []

    def yahoo(ticker, **options):
        appels.append(ticker)
        assert options["end"] == "2026-12-29" and options["auto_adjust"] is True
        return pd.read_csv(dossier / f"{ticker}.csv", parse_dates=["Date"]).set_index("Date")

    monkeypatch.setattr(paper_data.yf, "download", yahoo)
    r = prev.calculer(pd.Timestamp(archive["acquired_utc"]))
    assert appels == ["IWM", "SPY"]
    assert r["Target_Date"] == archive["Target_Date"]
    assert r["Sigma"] == pytest.approx(archive["Sigma"], abs=1e-12)
    assert r["Prevision_simple"] == pytest.approx(archive["Prevision_simple"], abs=1e-12)

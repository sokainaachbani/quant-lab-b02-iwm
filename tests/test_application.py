"""Intégration de la simulation et des écrans de risque. Aucun accès réseau."""

import numpy as np
import pandas as pd
import pytest
from src import paper, risk
from ui_b02.commun import lire, MARCHE, RISQUE
from ui_b02.moteur import TRAIN_ML, params_rf, simuler_validation, bilan_risque, stats, ML, G, A
from ui_b02.volatilite import synthese
from ui_b02.vue_garch import entrainer
from ui_b02.vue_risque import TRAIN


@pytest.mark.parametrize("mult,pct", [(1, 3.8731), (2, 0.97777)])
def test_d06(mult, pct):
    j = simuler_validation(mult=mult)
    assert len(j) == 501 and (j.Date < j.Target_Date).all()
    assert stats(j)["Cumulative_Return_Pct"] == pytest.approx(pct, abs=0.0001)
    assert stats(j, "Low")["Sessions"] + stats(j, "High")["Sessions"] == 501
    assert j.Exposure_Open.between(0, 1).all() and j.Cash.min() >= -1e-7
    np.testing.assert_allclose(j.Equity, 100000 + j.Net_PnL.cumsum())
    np.testing.assert_allclose(j.Total_Cost, 0.001 * mult * j.Notional)


def test_modeles():
    b = bilan_risque()
    assert len(b) == 22 and (b.Séances == 501).all()
    assert np.isfinite(b[["MAE", "QLIKE"]].to_numpy()).all()
    for nom in ML.values():
        for modele in [G, A]:
            j = simuler_validation(nom, modele)
            assert len(j) == 501 and j.Exposure_Close.between(0, 1).all()


def test_recurrence():
    d = synthese(lire(MARCHE), lire(RISQUE))
    p = risk.reglage(lire(risk.PARAMS))
    h = risk.suite(p, (d.Realise - d.Prevision).to_numpy()[:-1], d.Sigma.iloc[0] ** 2)
    np.testing.assert_allclose(np.sqrt(h), d.Sigma, atol=1e-12, rtol=0)
    v, e = risk.seuils(d.Prevision, d.Sigma, p[-1], 95)
    assert (e > v).all() and risk.couverture(-d.Realise, v, e, 95)["Dépassements"] == 21


@pytest.mark.parametrize("niveau", [95, 99])
def test_seuils_archives_sur_les_501_dates(niveau):
    d = synthese(lire(MARCHE), lire(RISQUE))
    assert len(d) == 501
    par = risk.reglage(lire(risk.PARAMS))
    var, es = risk.seuils(d.Prevision, d.Sigma, par[-1], niveau)
    np.testing.assert_allclose(var, d[f"VaR_{niveau}"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(es, d[f"ES_{niveau}"], atol=1e-12, rtol=0)


def test_garch_source_unique():
    assert risk.PARAMS == "reports/risk_ml/parametres_train.csv"
    table = lire(risk.PARAMS)
    cible = (table.Modele == "random_forest") & (table.Risque == "GARCH(1,1)")
    with pytest.raises(ValueError, match="absents ou ambigus"):
        risk.reglage(table[~cible])
    with pytest.raises(ValueError, match="absents ou ambigus"):
        risk.reglage(pd.concat([table, table[cible]]))
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        risk.reglage(table.drop(columns="Nu"))


def test_refit():
    d = synthese(lire(MARCHE), lire(RISQUE))
    p, s = entrainer(lire(TRAIN), lire(MARCHE), d)
    assert len(s) == 501 and 0 < p[1] + p[2] < 1
    h = risk.suite(p, (d.Realise - d.Prevision).to_numpy()[:-1], s[0] ** 2)
    np.testing.assert_allclose(np.sqrt(h), s, atol=1e-8, rtol=0)


@pytest.fixture(scope="module")
def cours():
    # Données fabriquées uniquement pour ce test. Aucun écrasement des journaux locaux.
    x = np.arange(34)
    p = pd.DataFrame(
        dict(
            Date=pd.date_range(paper.DEBUT, periods=len(x), freq=paper.SEANCE),
            IWM_Open=100 + np.sin(x),
            IWM_Close=100 + np.cos(x),
            SPY_Close=200 + np.sin(3 * x),
        )
    )
    return paper.controle(p, p.Date.iloc[-1])


@pytest.fixture(scope="module")
def modele():
    t = lire(TRAIN_ML)
    return (
        risk.construire_rf(t, params_rf()),
        risk.reglage(lire(risk.PARAMS)),
        t.IWM_Vol_20.median(),
    )


@pytest.mark.parametrize("cause", ["trou", "doublon", "invalide", "futur", "court"])
def test_controles(cours, cause):
    d = cours.copy()
    fin = d.Date.iloc[-1]
    if cause == "trou":
        d = d.drop(5)
    if cause == "doublon":
        d.loc[3, "Date"] = d.Date.iloc[2]
    if cause == "invalide":
        d.loc[0, "IWM_Open"] = np.nan
    if cause == "futur":
        fin = d.Date.iloc[-2]
    if cause == "court":
        d = d.iloc[:20]
    with pytest.raises(ValueError):
        paper.controle(d, fin)


def test_source(cours, monkeypatch):
    monkeypatch.setattr(paper, "cloture_disponible", lambda: cours.Date.iloc[-1])

    def charge(sym, **kwargs):
        assert kwargs["auto_adjust"] and kwargs["interval"] == "1d"
        t = cours.set_index("Date").filter(regex="^" + sym).copy()
        t.columns = pd.MultiIndex.from_tuples([(k.split("_")[1], sym) for k in t.columns])
        return t

    pd.testing.assert_frame_equal(cours, paper.telecharger(charge))


def calcul(cours, modele, gel="2026-11-20"):
    return paper.ecritures(
        *paper.simuler(paper.previsions(cours, *modele), gel), paper.VERSION, "CSV local", gel
    )


def test_gel(cours, modele):
    with pytest.raises(ValueError):
        calcul(cours, modele, cours.Date.iloc[-1])
    t = calcul(cours, modele, cours.Date.iloc[25])
    assert t.Date.min() == cours.Date.iloc[26] and len(t) == 8


def test_journal(cours, modele, tmp_path):
    db = tmp_path / "test.sqlite"
    assert paper.charger(db) is None

    def save(p):
        return paper.enregistrer(db, p, "2026-11-20", "CSV local", calcul(p, modele))

    a = save(cours.iloc[:21])
    assert len(a["journal"]) == 1 and a["journal"][0]["Etat"] == "En attente"
    b = save(cours.iloc[:28])
    assert b["journal"][0]["Etat"] == "Clôturé"
    assert b["journal"][0]["Enregistre_UTC"] == a["horodatage"]
    d = cours.copy()
    d.loc[1, "IWM_Close"] += 0.001
    with pytest.raises(ValueError, match="Historique"):
        save(d)
    c = save(cours)
    assert c == paper.charger(db) and len(c["journal"]) == 14
    with pytest.raises(ValueError, match="supplémentaire"):
        save(cours)
    assert c == paper.charger(db)



def test_suivi_officiel_d08_lecture_seule():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=20).run()
    next(b for b in app.button if b.label == "Paper trading").click().run()
    app.segmented_control(key="mode_paper").set_value("Suivi officiel D08").run()
    assert not app.exception
    textes = [el.value for el in (*app.info, *app.caption, *app.markdown)]
    assert any("Suivi prospectif officiel D08" in t for t in textes)
    from ui_b02.vue_paper import D08_JOURNAL, D08_STATE, D08_CFG
    import json
    journal = pd.read_csv(D08_JOURNAL)
    state = json.loads(D08_STATE.read_text(encoding="utf-8-sig"))
    cfg = json.loads(D08_CFG.read_text(encoding="utf-8-sig"))["config"]
    assert state["Sessions"] == len(journal)
    compteur = f"{len(journal)} / {cfg['minimum_sessions']}"
    assert any(cfg["version"] in t and compteur in t for t in textes)
    if journal.empty:
        assert any("Aucune séance clôturée" in t for t in textes)
    else:
        assert journal.Date.iloc[-1] == state["Date"]
        assert any(state["Date"] in t and journal.Signal.iloc[-1] in t for t in textes)


def test_suivi_officiel_d08_avec_seance(tmp_path):
    from streamlit.testing.v1 import AppTest

    cfg = tmp_path / "paper_trading.json"
    cfg.write_text(
        '{"frozen_at_utc":"2026-12-27T14:10:32+00:00","config":{"version":"B02-D08-v1","minimum_sessions":5,"rules":{"initial_capital_usd":100000.0}}}',
        encoding="utf-8",
    )
    state = tmp_path / "portfolio_state.json"
    state.write_text(
        '{"Cash":99500.0,"Date":"2026-12-28","Equity":100250.0,"Sessions":1,"Shares":5}',
        encoding="utf-8",
    )
    journal = tmp_path / "journal.csv"
    journal.write_text(
        "Date,Signal,Trade,Quantity,Shares,Open,Close,Total_Cost,Cash,Net_PnL,Equity,Reason\n"
        "2026-12-28,BUY,BUY,5,5,210.0,211.0,1.05,99500.0,250.0,100250.0,Prevision > 0.20%\n",
        encoding="utf-8",
    )

    script = f"""
from pathlib import Path
from ui_b02.vue_paper import suivi_officiel_d08
suivi_officiel_d08(Path(r"{cfg}"), Path(r"{state}"), Path(r"{journal}"))
"""
    app = AppTest.from_string(script, default_timeout=20).run()
    assert not app.exception
    textes = [el.value for el in (*app.info, *app.caption, *app.markdown)]
    assert any("1 / 5" in t for t in textes)
    assert any("2026-12-28" in t and "BUY" in t for t in textes)
    assert len(app.dataframe) == 1

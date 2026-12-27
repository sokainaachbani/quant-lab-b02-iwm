"""Tests de la page Modèles sur les fichiers de validation, sans lecture du Test."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ui_b02.benchmark import (
    FAMILLES,
    TRIS,
    EQUILIBRE,
    DIRECTION,
    HAUSSES,
    BAISSES,
    confusion,
    indicateurs,
    tableau,
    classer,
    journal,
    filtrer,
    en_memoire,
    famille,
)
from ui_b02.comparaison import RF, NOMS


@pytest.fixture(scope="module")
def reference():
    from ui_b02.laboratoire import charger

    b, p, s, i = charger()
    return b, p, tableau(b, p)


def test_catalogue(reference):
    b, p, t = reference
    assert len(b) == 501
    assert set(p) == {m for g in FAMILLES.values() for m in g} | set(NOMS.values())
    assert len(t) == 19 and t.index.is_unique
    assert set(t.Famille) == set(FAMILLES) | {"Baselines"}
    assert famille("GRU · essai local") == "Réseaux de neurones"


def test_matrices_reelles(reference):
    b, p, t = reference
    for nom, m in {
        "LSTM": [[254, 8], [227, 12]],
        "GRU": [[126, 136], [116, 123]],
        "MLP": [[38, 224], [22, 217]],
        RF: [[139, 123], [112, 127]],
    }.items():
        a = confusion(b.Realise, p[nom])
        np.testing.assert_array_equal(a[:2, :2], m)
        assert a.sum() == 501
        assert t.loc[nom, EQUILIBRE] == pytest.approx(50 * (m[0][0] / 262 + m[1][1] / 239))


def test_baseline_nulle(reference):
    b, p, t = reference
    z = NOMS["Zero_Return"]
    m = confusion(b.Realise, p[z])
    assert m[:, 2].tolist() == [262, 239, 0]
    assert t.loc[z, "Prévisions nulles"] == 501
    assert t.loc[z, EQUILIBRE] == t.loc[z, DIRECTION] == 0


def test_vrai_zero():
    a = confusion([0, 1, -1], [0, 0, 1])
    assert a[2, 2] == 1 and a[0, 2] == 1 and a[1, 0] == 1 and a.sum() == 3
    assert indicateurs([1, 0, -1], [1, 0, -1])[EQUILIBRE] == 100


def test_classe_absente():
    v = indicateurs([1, 1], [1, 1])
    assert np.isnan(v[EQUILIBRE]) and np.isnan(v[BAISSES]) and v[HAUSSES] == 100


@pytest.mark.parametrize("p", [[1], [], [np.nan, 1], [0, np.inf], [[0], [1]]])
def test_rejet(p):
    with pytest.raises(ValueError):
        confusion([1, 1], p)


@pytest.mark.parametrize("k", TRIS)
def test_tri(reference, k):
    b, p, t = reference
    r = classer(t, k)
    assert r.iloc[0].Rang == 1
    assert r[k].is_monotonic_increasing if k in ("MAE", "RMSE") else r[k].is_monotonic_decreasing
    if k in ("MAE", "RMSE"):
        assert r.index[0] == RF
    if k in (DIRECTION, EQUILIBRE):
        assert r.index[0] == "Gradient Boosting"


def test_essais_et_ex_aequo(reference):
    b, p, t = reference
    n = "GRU · essai local"
    d = tableau(b, {**p, n: p["GRU"]}, [n])
    assert len(classer(d, "MAE")) == 19
    assert classer(d, "MAE", "Mes essais").index.tolist() == [n]
    r = classer(d, "RMSE", "Tout", "Réseaux de neurones")
    assert len(r) == 4 and r.loc[n, "Rang"] == r.loc["GRU", "Rang"]
    assert len(classer(d, "MAE", "Références", "Baselines")) == 5


def test_journal(reference):
    b, p, t = reference
    d = journal(b, p, "GRU", "LSTM")
    assert len(d) == 501 and (d.Date < d.Target_Date).all()
    assert d.Correct.sum() == 249 and d.Correct_comparateur.sum() == 266
    assert d.Erreur_absolue.mean() == pytest.approx(t.loc["GRU", "MAE"])
    assert len(filtrer(d, "Erreurs de sens")) == 252
    assert len(filtrer(d, "Hausses manquées")) == 136
    assert len(filtrer(d, "Baisses manquées")) == 116
    assert len(filtrer(d, "Désaccords")) == np.sum(np.sign(p["GRU"]) != np.sign(p["LSTM"]))
    assert sum(len(filtrer(d, "Toutes", y)) for y in [2023, 2024]) == 501
    np.testing.assert_allclose(d.Residu_comparateur, b.Realise - p["LSTM"])


def test_registre_perime(reference):
    b, p, t = reference
    mauvais = b.copy()
    mauvais.loc[0, "Realise"] += 1
    s = {
        "essai_gru": {"base": mauvais},
        "essai_lstm": {"base": b},
        "essais_lineaires": {"OLS": {"base": mauvais, "nom": "OLS · essai D05"}},
    }
    assert list(en_memoire(s, b)) == ["LSTM · essai local"]
    assert not s["essais_lineaires"] and "essai_gru" not in s


def test_navigation():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
    ).run()

    def clic(nom):
        next(button for button in app.button if button.label == nom).click().run()
        assert not app.exception and not app.error

    clic("Modèles")
    app.radio(key="groupe_b02").set_value("Régressions").run()
    clic("Entraîner Ridge")
    app.radio(key="groupe_b02").set_value("Arbres").run()
    app.radio(key="zone_b02").set_value("Mes essais").run()
    clic("Comparer")
    assert "Ridge · essai" in app.selectbox(key="modele_b02").value
    for mode in ["Prévisions", "Résidus", "Directions", "Classement", "Journal"]:
        app.radio(key="analyse_b02").set_value(mode).run()
        assert not app.exception and not app.error
    app.radio(key="zone_b02").set_value("Mes essais").run()
    clic("Explorer")
    assert app.radio(key="modele_atelier").value == "Ridge"
    clic("Retirer l’essai Ridge")
    app.radio(key="zone_b02").set_value("Mes essais").run()
    assert any("Aucun essai" in i.value for i in app.info)

"""Tests D07 sur Train et Validation uniquement. Aucun accès réseau."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.arbres import CODES, configuration, entrainer_arbre, inspecter
from ui_b02.comparaison import aligner, calendrier, scores
from ui_b02.lineaires import MANIFESTE

ROOT = Path(__file__).resolve().parents[1]


def lire(nom):
    return pd.read_csv(ROOT / nom, parse_dates=["Date", "Target_Date"])


@pytest.fixture(scope="module")
def donnees():
    b = calendrier(
        pd.read_csv(ROOT / "data/processed/econometric_splits/validation.csv", parse_dates=["Date"])
    )
    t = lire("data/processed/ml_splits/train_features.csv")
    v = lire("data/processed/ml_splits/validation_features.csv")
    return b, t, v, (ROOT / MANIFESTE).read_text(encoding="utf-8-sig")


@pytest.fixture(scope="module", params=CODES)
def essai(request, donnees):
    b, t, v, texte = donnees
    return entrainer_arbre(b, t, v, request.param, texte)


def test_reglages_optuna(essai):
    opt = pd.read_csv(ROOT / "results/optimization/best_params.csv").set_index("Model")
    p = json.loads(opt.loc[essai["code"], "Best_Params"])
    assert essai["params"] == dict(p, random_state=42)
    assert essai["n"] == 1237 and essai["x_val"].shape == (501, 30)
    assert "Target" not in essai["variables"]


def test_501_previsions_d05(essai):
    code = essai["code"]
    base = essai["base"]
    ref = lire("reports/risk_ml/volatilite_validation.csv")
    serie = ref[(ref.Modele == code) & (ref.Risque == "GARCH(1,1)")]
    p = essai["previsions"]
    attendu = aligner(base, serie, {"Prevision": code})[code]
    np.testing.assert_allclose(p, attendu, rtol=0, atol=1e-8)
    assert scores(base.Realise, {code: p}).loc[code, "Sens correct"] == (
        265 if code == "decision_tree" else 266
    )
    if code == "random_forest":
        d06 = lire("reports/risk_ml/B02_RF_GARCH_validation.csv")
        np.testing.assert_allclose(
            p, aligner(base, d06, {"Prevision": code})[code], rtol=0, atol=1e-8
        )


def test_importances(essai):
    table = essai["importance"]
    assert len(table) == 30 and table.Variable.is_unique
    assert table.Importance.is_monotonic_decreasing and (table.Importance >= 0).all()
    assert table.Importance.sum() == pytest.approx(1)
    if essai["code"] == "decision_tree":
        assert set(table.loc[table.Importance > 0, "Variable"]) == {"IWM_Lag_5", "IWM_Vol_5"}
        assert essai["modele"].get_n_leaves() == 3


def test_feuilles_et_noeuds(essai):
    # Toutes les séances de l'arbre seul et chaque arbre de la forêt sur trois dates.
    foret = essai["code"] == "random_forest"
    for i in ([0, 250, 500] if foret else range(501)):
        feuilles = []
        for numero in range(1, 151 if foret else 2):
            vue = inspecter(essai, i, numero)
            t = vue["arbre"]
            x = essai["x_val"][i : i + 1]
            assert vue["chemin"][-1] == t.apply(x)[0]
            assert vue["prediction"] == pytest.approx(t.predict(x)[0])
            for nom, val, seuil, oui in vue["etapes"]:
                assert val == x[0, essai["variables"].index(nom)]
                assert (float(np.float32(val)) <= seuil) == oui
            feuilles.append(vue["prediction"])
        assert np.mean(feuilles) == pytest.approx(essai["previsions"][i])


def test_cibles_validation_facultatives(essai, donnees):
    b, t, v, texte = donnees
    autre = entrainer_arbre(b, t, v.drop(columns=["Target"]).iloc[::-1], essai["code"], texte)
    np.testing.assert_allclose(essai["previsions"], autre["previsions"], atol=1e-14, rtol=0)


def test_erreur_selection(essai):
    with pytest.raises(ValueError):
        inspecter(essai, 501)
    with pytest.raises(ValueError):
        inspecter(essai, 0, 0)


def test_separation_chronologique(donnees):
    b, t, v, texte = donnees
    with pytest.raises(ValueError, match="Train"):
        entrainer_arbre(b, t.iloc[1:], v, "decision_tree", texte)
    with pytest.raises(ValueError, match="cibles"):
        entrainer_arbre(b, t, v.iloc[1:], "decision_tree", texte)


def test_parametres_refuses(donnees):
    data = json.loads(donnees[-1])
    data["models"]["random_forest"]["hyperparameters"]["max_features"] = 1.1
    with pytest.raises(ValueError, match="D05"):
        configuration(json.dumps(data), "random_forest")
    with pytest.raises(ValueError, match="D05"):
        configuration("{}", "decision_tree")

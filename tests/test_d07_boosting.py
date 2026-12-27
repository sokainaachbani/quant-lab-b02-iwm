"""B02. Contrôles de la progression, des références et de la séparation temporelle."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.boosting import configuration, entrainer_boosting, progression, TOLERANCE
from ui_b02.comparaison import calendrier, aligner, scores
from ui_b02.lineaires import MANIFESTE

ROOT = Path(__file__).resolve().parents[1]


def lire(nom):
    return pd.read_csv(ROOT / nom, parse_dates=["Date", "Target_Date"])


@pytest.fixture(scope="module")
def donnees():
    base = calendrier(
        pd.read_csv(ROOT / "data/processed/econometric_splits/validation.csv", parse_dates=["Date"])
    )
    t = lire("data/processed/ml_splits/train_features.csv")
    v = lire("data/processed/ml_splits/validation_features.csv")
    return base, t, v, (ROOT / MANIFESTE).read_text(encoding="utf-8-sig")


@pytest.fixture(
    scope="module",
    params=[("gradient_boosting", False), ("xgboost", False), ("xgboost", True)],
    ids=["gradient", "xgb_local", "xgb_gele"],
)
def essai(request, donnees):
    b, t, v, source = donnees
    code, gele = request.param
    return entrainer_boosting(b, t, v, code, source, gele=gele)


def test_params_et_forme(essai):
    code = essai["code"]
    opt = pd.read_csv(ROOT / "results/optimization/best_params.csv").set_index("Model")
    exact = json.loads(opt.loc[code, "Best_Params"])
    assert essai["params"] == dict(exact, random_state=42)
    assert essai["n"] == 1237
    assert essai["cumul"].shape == (exact["n_estimators"] + 1, 501)
    assert np.isfinite(essai["cumul"]).all()


def test_corrections(essai, donnees):
    depart = donnees[1].Target.mean()
    z = essai["cumul"]
    np.testing.assert_allclose(z[0], depart, atol=1e-9, rtol=0)
    for i in (0, 38, 218, 500):
        journal = progression(essai, i)
        assert (
            journal.Target_Date.nunique() == 1
            and journal.Target_Date.iloc[0] == donnees[0].Target_Date.iloc[i]
        )
        assert journal.Correction.iloc[0] == 0
        np.testing.assert_allclose(
            z[0, i] + journal.Correction.cumsum(), z[:, i], atol=1e-13, rtol=0
        )
        assert journal.Prevision.iloc[-1] == essai["previsions"][i]


def test_erreurs(essai):
    d = essai["courbe"]
    for k in [0, 1, 50, len(d) - 1]:
        y = essai["base"].Realise.to_numpy()
        diff = essai["cumul"][k] - y
        assert d.Arbres.iloc[k] == k
        assert d.MAE_Validation.iloc[k] == pytest.approx(np.abs(diff).mean())
        assert d.RMSE_Validation.iloc[k] == pytest.approx(np.sqrt(np.mean(diff**2)))
    assert d.RMSE_Train.iloc[-1] < d.RMSE_Train.iloc[0]


def test_importance(essai):
    tab = essai["importance"]
    assert len(tab) == 30 and tab.Variable.is_unique
    assert tab.Variable.str.startswith(("IWM_", "SPY_")).all()
    assert tab.Importance.is_monotonic_decreasing and (tab.Importance >= 0).all()
    assert tab.Importance.sum() == pytest.approx(1, abs=1e-6)


def test_previsions_et_reference(essai, donnees):
    code = essai["code"]
    b, t, v, source = donnees
    if code == "xgboost" and not essai["gele"]:
        # L'essai doit reproduire le constructeur du dépôt dans le même environnement.
        from src.models.xgboost_model import build_model

        params = essai["params"].copy()
        graine = params.pop("random_state")
        modele = build_model(params, seed=graine)
        noms = [col for col in t if col not in ("Date", "Target_Date", "Target", "Split")]
        modele.fit(t[noms], t.Target)
        for k in (1, 25, 250):
            np.testing.assert_allclose(
                essai["cumul"][k],
                modele.predict(v[noms], iteration_range=(0, k)),
                rtol=0,
                atol=TOLERANCE,
            )
        return
    ref = lire("reports/risk_ml/volatilite_validation.csv")
    ref = ref[(ref.Modele == code) & (ref.Risque == "GARCH(1,1)")]
    attendu = aligner(b, ref, {"Prevision": code})[code]
    np.testing.assert_allclose(essai["previsions"], attendu, rtol=0, atol=TOLERANCE)
    assert scores(b.Realise, {code: essai["previsions"]}).loc[code, "Sens correct"] == (
        268 if code == "gradient_boosting" else 264
    )


def test_dates_et_configuration(donnees):
    b, t, v, source = donnees
    with pytest.raises(ValueError, match="cibles"):
        entrainer_boosting(b, t, v.iloc[1:], "gradient_boosting", source)
    with pytest.raises(ValueError, match="Paramètres"):
        configuration("{}", "xgboost")
    modif = json.loads(source)
    modif["models"]["xgboost"]["sha256"] = "autre"
    with pytest.raises(ValueError, match="autre version"):
        entrainer_boosting(b, t, v, "xgboost", json.dumps(modif), gele=True)


@pytest.mark.parametrize("code", ["gradient_boosting", "xgboost"])
def test_independance_cible_validation(donnees, code):
    b, t, v, source = donnees
    # Trois étapes suffisent pour tester que le modèle ignore la cible à venir.
    modif = json.loads(source)
    modif["models"][code]["hyperparameters"]["n_estimators"] = 3
    simple = json.dumps(modif)
    v = v.drop(columns=["Target"])
    e = entrainer_boosting(b, t, v, code, simple)
    autre = b.copy()
    autre.loc[500, "Realise"] += 1
    e2 = entrainer_boosting(autre, t, v.iloc[::-1], code, simple)
    np.testing.assert_allclose(e["cumul"], e2["cumul"], atol=1e-9, rtol=0)
    assert e2["courbe"].MAE_Validation.iloc[-1] > e["courbe"].MAE_Validation.iloc[-1]

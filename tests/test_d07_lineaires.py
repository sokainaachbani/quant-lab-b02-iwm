"""Essais du laboratoire sur les données locales Train et Validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.comparaison import calendrier, matrices_ml
from ui_b02.lineaires import creer_modele, entrainer_lineaire
from ui_b02.coefficients import decrire

DOSSIER = Path(__file__).resolve().parents[1] / "data/processed"


@pytest.fixture(scope="module")
def echantillons():
    def lire(partie):
        return pd.read_csv(
            DOSSIER / f"ml_splits/{partie}_features.csv", parse_dates=["Date", "Target_Date"]
        )

    prix = pd.read_csv(DOSSIER / "econometric_splits/validation.csv", parse_dates=["Date"])
    return calendrier(prix), lire("train"), lire("validation")


@pytest.mark.parametrize(
    "famille, alpha, part",
    [
        ("OLS", None, None),
        ("Ridge", 1000, None),
        ("Lasso", 0.001, None),
        ("Elastic Net", 0.001, 0.5),
    ],
)
def test_predictions_et_coefficients(echantillons, famille, alpha, part):
    base, train, val = echantillons
    essai = entrainer_lineaire(base, train, val, famille, alpha, part)
    assert essai["n"] == 1237 and essai["previsions"].shape == (501,)
    assert np.isfinite(essai["previsions"]).all()
    coef = essai["coefficients"]
    assert len(coef) == 31 and "Target" not in coef
    assert coef["intercept"] == pytest.approx(train.Target.mean(), abs=1e-10)
    assert all(decrire(famille, nom, x)[1] for nom, x in coef.items())
    variables = [c for c in coef if c != "intercept"]
    poids = np.array([coef[c] for c in variables])
    assert essai["actifs"] == np.count_nonzero(poids)
    z = (val[variables] - train[variables].mean()) / train[variables].std(ddof=0)
    np.testing.assert_allclose(
        essai["previsions"], coef["intercept"] + z.to_numpy() @ poids, atol=1e-10
    )


def test_val_sans_cible_et_sans_influence_du_futur(echantillons):
    base, train, val = echantillons
    avant = entrainer_lineaire(base, train, val, "Ridge", 1000)
    modifie = val.drop(columns=["Target"])
    modifie.loc[modifie.index[-1], "IWM_Vol_20"] += 0.01
    apres = entrainer_lineaire(base, train, modifie, "Ridge", 1000)
    np.testing.assert_allclose(avant["previsions"][:-1], apres["previsions"][:-1], atol=1e-12)
    assert avant["coefficients"] == pytest.approx(apres["coefficients"])
    assert avant["previsions"][-1] != apres["previsions"][-1]


def test_dates_decalees(echantillons):
    base, train, val = echantillons
    with pytest.raises(ValueError, match="Train"):
        matrices_ml(base, train.drop(index=5), val)
    with pytest.raises(ValueError, match="cibles"):
        matrices_ml(base, train, val.iloc[1:])


def test_lasso_tous_les_poids_nuls(echantillons):
    essai = entrainer_lineaire(*echantillons, "Lasso", 1)
    assert essai["actifs"] == 0
    np.testing.assert_allclose(essai["previsions"], echantillons[1].Target.mean())


@pytest.mark.parametrize(
    "famille,alpha,part", [("OLS", 1, None), ("Lasso", 0, None), ("Elastic Net", 0.01, 1.5)]
)
def test_parametres_invalides(famille, alpha, part):
    with pytest.raises(ValueError):
        creer_modele(famille, alpha, part)


@pytest.mark.parametrize("famille", ["OLS", "Ridge", "Lasso", "Elastic Net"])
def test_reproduit_d05(echantillons, famille):
    from ui_b02.lineaires import CODES, MANIFESTE, parametres_d05
    from ui_b02.comparaison import aligner
    import json

    root = DOSSIER.parents[1]
    contenu = (root / MANIFESTE).read_text(encoding="utf-8-sig")
    alpha, part = parametres_d05(contenu, famille)
    if famille != "OLS":
        optuna = pd.read_csv(root / "results/optimization/best_params.csv").set_index("Model")
        params = json.loads(optuna.loc[CODES[famille], "Best_Params"])
        assert (alpha, part) == (params["alpha"], params.get("l1_ratio"))
    essai = entrainer_lineaire(*echantillons, famille, alpha, part)
    table = pd.read_csv(
        root / "reports/risk_ml/volatilite_validation.csv", parse_dates=["Date", "Target_Date"]
    )
    serie = table[(table.Modele == CODES[famille]) & (table.Risque == "GARCH(1,1)")]
    attendu = aligner(echantillons[0], serie, {"Prevision": famille})[famille]
    np.testing.assert_allclose(essai["previsions"], attendu, atol=1e-8, rtol=0)


def test_manifeste_invalide():
    from ui_b02.lineaires import parametres_d05

    with pytest.raises(ValueError, match="D05"):
        parametres_d05('{"models":{"ridge":{"seed":42,"hyperparameters":{"alpha":-1}}}}', "Ridge")

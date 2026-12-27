"""Descriptions des paramètres des quatre familles du laboratoire."""

from pathlib import Path
import numpy as np
import pandas as pd

from ui_b02.coefficients import decrire, tableau_coefficients
from ui_b02.comparaison import calendrier, entrainer_ridge


def test_retards_ordinaires():
    assert "séance précédente" in decrire("ARIMA", "ma.L1", -0.07)[1]
    assert "2 séances" in decrire("ARIMA", "ma.L2", 0.1)[1]
    assert "rendement" in decrire("ARIMA", "ar.L2", 0.1)[1]


def test_retards_saisonniers():
    for nom in ("ar.S.L5", "ma.S.L5"):
        texte = decrire("SARIMA", nom, 0.05)[1]
        assert "5 séances" in texte and "saisonnier" in texte
    assert "erreur" in decrire("SARIMA", "ma.S.L5", 0.02)[1]


def test_variance_et_constante():
    assert "1,67 %" in decrire("ARIMA", "sigma2", 0.00027908)[1]
    assert "0,0146 %" in decrire("ARIMA", "const", 0.00014603)[1]
    assert "fixe" in decrire("SARIMA", "intercept", 0.00013)[1]


def test_spy_signe_et_nom():
    nom, texte = decrire("SARIMAX", "x1", -0.34069844)
    assert nom == "SPY_Return_lag1" and "-0,341" in texte
    assert "+0,210" in decrire("SARIMAX", nom, 0.21)[1]


def test_tableau_lisible():
    html = tableau_coefficients("ARIMA", {"const": 0.00014603, "ma.L1": -0.07, "<test>": 0})
    assert "Interprétation" in html and "0,00014603" in html
    assert "&lt;test&gt;" in html and "<test>" not in html


def test_ridge_avec_et_sans_tableau():
    base = Path(__file__).resolve().parents[1] / "data/processed"
    t, v = [
        pd.read_csv(base / "ml_splits" / f"{n}_features.csv", parse_dates=["Date", "Target_Date"])
        for n in ("train", "validation")
    ]
    dates = calendrier(
        pd.read_csv(base / "econometric_splits/validation.csv", parse_dates=["Date"])
    )
    p = entrainer_ridge(dates, t, v, 1000)
    p2, coefs = entrainer_ridge(dates, t, v, 1000, avec_coefficients=True)
    np.testing.assert_allclose(p, p2, rtol=0, atol=1e-14)
    assert len(coefs) == 31
    for nom, val in coefs.items():
        assert "cette variable" not in decrire("Ridge", nom, val)[1]
    assert "Somme" in decrire("Ridge", "IWM_Momentum_20", 0.002)[1]
    assert "Écart-type" in decrire("Ridge", "SPY_Vol_5", 0.002)[1]

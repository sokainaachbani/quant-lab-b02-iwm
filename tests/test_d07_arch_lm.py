"""Contrôles croisés du diagnostic ARCH avec les fonctions de référence de statsmodels."""

from pathlib import Path
import inspect
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import het_arch
from ui_b02.volatilite import synthese
from ui_b02 import diagnostic_arch as da

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fichiers():
    def cours(p):
        return pd.read_csv(
            BASE / f"data/processed/econometric_splits/{p}.csv", parse_dates=["Date"]
        )

    return cours("train"), synthese(
        cours("validation"),
        pd.read_csv(
            BASE / "reports/risk_ml/B02_RF_GARCH_validation.csv",
            parse_dates=["Date", "Target_Date"],
        ),
    )


@pytest.fixture(scope="module")
def donnees(fichiers):
    t, d = fichiers
    return da.apprentissage(t), da.validation(d)


def test_ar_train(fichiers, donnees):
    t, _ = fichiers
    u, _ = donnees
    assert len(u) == 1257 and u.Erreur_AR.isna().sum() == 10
    ref = AutoReg(t.IWM_Return, lags=10, trend="c").fit().resid
    np.testing.assert_allclose(da.serie(u, "Erreur_AR"), ref, rtol=1e-8, atol=1e-12)
    assert u.Date.max().year == 2022


def test_calendrier_et_sigma(fichiers, donnees):
    _, d = fichiers
    _, u = donnees
    assert (u.Date == d.Target_Date).all() and (u.Decision == d.Date).all()
    np.testing.assert_allclose(u.Erreur_RF, d.Realise - d.Prevision)
    np.testing.assert_allclose(u.Standardisee, u.Erreur_RF / d.Sigma)
    assert len(u) == 501


@pytest.mark.parametrize(
    "idx,cle",
    [(0, "Rendement"), (0, "Erreur_AR"), (1, "Rendement"), (1, "Erreur_RF"), (1, "Standardisee")],
)
def test_acf(donnees, idx, cle):
    x = da.serie(donnees[idx], cle)
    a = da.correlogramme(x)
    assert a.Retard.tolist() == list(range(1, 21))
    for champ, v in [(a.ACF, x), (a.ACF_carre, x * x)]:
        np.testing.assert_allclose(champ, acf(v, nlags=20, fft=False)[1:], atol=1e-12)


@pytest.mark.parametrize("q", da.RETARDS)
@pytest.mark.parametrize("idx,cle", [(0, "Erreur_AR"), (1, "Erreur_RF"), (1, "Standardisee")])
def test_statistiques(donnees, idx, cle, q):
    u = donnees[idx]
    x = da.serie(u, cle)
    resultats = da.diagnostics(u, q, 0.05).set_index("Serie").loc[da.SERIES[cle]]
    extras = (
        {"result_object": False}
        if "result_object" in inspect.signature(het_arch).parameters
        else {}
    )
    lm, p = het_arch(x, nlags=q, ddof=11 if idx == 0 else 0, **extras)[:2]
    assert resultats.LM == pytest.approx(lm, rel=1e-10)
    assert resultats.p_value == pytest.approx(p, rel=1e-9, abs=0)
    assert resultats.Rejet == (p < 0.05)
    assert resultats.N_utile == len(x) - q


@pytest.mark.parametrize("s", da.SEUILS)
def test_reperes(donnees, s):
    t, v = donnees
    assert da.diagnostics(t, 10, s).Rejet.tolist() == [True]
    assert da.diagnostics(v, 10, s).Rejet.tolist() == [False, False]
    np.testing.assert_allclose(da.diagnostics(v, 10, s).p_value, [0.6095028, 0.4807691], atol=1e-6)


@pytest.mark.parametrize("idx,date", [(0, "2020-03-05"), (1, "2024-07-11")])
def test_fenetre(donnees, idx, date):
    t, i, j = da.regroupement(donnees[idx])
    assert t.Date[i] == pd.Timestamp(date) and j == i + 19
    assert t.Moyenne_carres_20.iloc[:19].isna().all()
    assert t.Moyenne_carres_20[j] == pytest.approx(np.mean(t.Rendement.iloc[i : j + 1] ** 2))


def test_erreurs(fichiers):
    t, d = fichiers
    for invalide in [t.iloc[1:], t.assign(Date=t.Date.max()), t.assign(IWM_Return=0)]:
        with pytest.raises(ValueError):
            da.apprentissage(invalide)
    for invalide in [d.iloc[1:], d.assign(Sigma=0), d.assign(Sigma=np.nan), d.iloc[::-1]]:
        with pytest.raises(ValueError):
            da.validation(invalide)
    with pytest.raises(ValueError):
        da.test_lm(np.ones(100), 10)
    with pytest.raises(ValueError):
        da.correlogramme(np.ones(100))

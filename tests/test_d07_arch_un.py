"""Tests de calcul, de chronologie et d'isolation de l'atelier ARCH(1)."""

from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from ui_b02.arch_un import entrainer, prevoir, scenario, variance, estimer, archive
from ui_b02.diagnostic_arch import apprentissage, test_lm as calcul_lm

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def exemple():
    def cours(p):
        return pd.read_csv(
            BASE / f"data/processed/econometric_splits/{p}.csv", parse_dates=["Date"]
        )

    t, v = cours("train"), cours("validation")
    m = entrainer(t)
    return m, t, v, prevoir(m, t, v)


def test_estimation_independante(exemple):
    m, t, _, _ = exemple
    e = apprentissage(t).Erreur_AR.dropna().to_numpy() * 100
    assert len(e) == m.n_residus == 1247

    # Autre paramétrisation et autre solveur pour la même vraisemblance conditionnelle.
    def objectif(x):
        s = np.exp(x[0]) + e[:-1] ** 2 / (1 + np.exp(-x[1]))
        return np.mean(np.log(s) + e[1:] ** 2 / s)

    sol = minimize(
        objectif, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12}
    )
    assert sol.success
    assert m.omega == pytest.approx(np.exp(sol.x[0]) / 10000, rel=1e-6)
    assert m.alpha == pytest.approx(1 / (1 + np.exp(-sol.x[1])), rel=1e-6)


def test_mise_echelle(exemple):
    m, t, _, _ = exemple
    w, a, _ = estimer(apprentissage(t).Erreur_AR.dropna().to_numpy() * 100)
    assert w == pytest.approx(m.omega * 10000)
    assert a == pytest.approx(m.alpha)


def test_501_previsions(exemple):
    m, t, v, d = exemple
    assert len(d) == 501
    assert d.Date[0] == pd.Timestamp("2023-01-03")
    assert d.Target_Date.iloc[-1] == pd.Timestamp("2024-12-31")
    np.testing.assert_allclose(d.Sigma_ARCH**2, m.omega + m.alpha * d.Erreur_t**2)
    np.testing.assert_allclose(d.Z * d.Sigma_ARCH, d.Realise - d.Prevision_AR)
    np.testing.assert_allclose(d.Erreur_cible[:-1], d.Erreur_t[1:])
    np.testing.assert_allclose(d.Prevision_AR[:-1], d.Moyenne_t[1:])
    assert d.Moyenne_t[0] == pytest.approx(
        m.beta[0] + np.dot(m.beta[1:], t.IWM_Return.iloc[-10:][::-1])
    )
    assert (d.Sigma_ARCH > 0).all()


@pytest.mark.parametrize("i", [0, 1, 247, 492, 493, 500])
def test_absence_de_fuite(exemple, i):
    m, t, v, d = exemple
    change = v.drop(columns="IWM_Return").copy()
    change.loc[i + 1 :, "IWM_Close"] *= 1.1
    q = prevoir(m, t, change)
    cols = ["Sigma_ARCH", "Prevision_AR", "Moyenne_t", "Historique_20", "Erreur_t"]
    pd.testing.assert_frame_equal(q.loc[:i, cols], d.loc[:i, cols])
    assert q.Realise[i] != d.Realise[i]


def test_choc_decembre(exemple):
    _, _, _, d = exemple
    assert d.Date[493] == pd.Timestamp("2024-12-18")
    assert d.Erreur_t[493] == pytest.approx(-0.046125985)
    assert d.Sigma_ARCH[493] == pytest.approx(0.0314503803, rel=1e-5)
    assert d.Z[492] == pytest.approx(-3.070812, rel=1e-5)
    assert calcul_lm(d.Z, 10)["p_value"] == pytest.approx(0.4647101, rel=1e-5)


@pytest.mark.parametrize("choc", [0, 0.01, -0.05, 0.1])
def test_scenarios(exemple, choc):
    m = exemple[0]
    s = scenario(m, choc)
    assert len(s) == 10
    np.testing.assert_allclose(s.Variance_prevue, scenario(m, -choc).Variance_prevue)
    long = m.omega / (1 - m.alpha)
    np.testing.assert_allclose(
        s.Variance_prevue, long + m.alpha ** np.arange(1, 11) * (choc**2 - long)
    )
    assert variance(m, 2 * choc) - m.omega == pytest.approx(4 * (variance(m, choc) - m.omega))


def test_reference_d06(exemple):
    d = exemple[-1]
    t = pd.read_csv(
        BASE / "reports/risk_ml/volatilite_validation.csv", parse_dates=["Date", "Target_Date"]
    )
    u = archive(d, t.iloc[::-1])
    assert u.Sigma_RF_ARCH[493] == pytest.approx(0.029075992)
    pd.testing.assert_frame_equal(d, u[d.columns])
    with pytest.raises(ValueError):
        archive(d, t[t.Date > d.Date.min()])
    with pytest.raises(ValueError):
        archive(d, t.assign(Sigma=-1))


def test_anomalies(exemple):
    with pytest.raises(ValueError):
        estimer(np.ones(100))
    with pytest.raises(ValueError):
        estimer(np.full(100, np.nan))
    with pytest.raises(ValueError):
        variance(replace(exemple[0], alpha=1.0), 0.02)
    with pytest.raises(ValueError):
        variance(replace(exemple[0], omega=0.0), 0.02)

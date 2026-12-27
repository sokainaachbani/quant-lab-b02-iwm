"""Vérifier le parcours Risque du D07 sur les archives locales B02."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.volatilite import HORIZONS, fenetre, glissantes, historique, synthese

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def csv():
    def cours(nom):
        return pd.read_csv(
            RACINE / f"data/processed/econometric_splits/{nom}.csv", parse_dates=["Date"]
        )

    return (
        cours("train"),
        cours("validation"),
        pd.read_csv(
            RACINE / "reports/risk_ml/B02_RF_GARCH_validation.csv",
            parse_dates=["Date", "Target_Date"],
        ),
    )


@pytest.fixture(scope="module")
def series(csv):
    train, val, ref = csv
    d = synthese(val, ref)
    p = historique(train, val)
    return p, d, glissantes(p, d)


def test_repere_d06(series):
    p, d, a = series
    assert len(d) == 501 and d.Depassement_95.sum() == 21 and d.Depassement_99.sum() == 6
    assert d.Sigma.mean() == pytest.approx(0.013275, abs=1e-6)
    assert (d.Perte - d.VaR_95).idxmax() == 492
    assert d.Target_Date[492] == pd.Timestamp("2024-12-18")
    assert d.Perte[492] == pytest.approx(0.04528221, abs=1e-8)
    np.testing.assert_allclose(a.Vol_20, d.IWM_Vol_20, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.loc[d.Target_Date, "Rendement"], d.Realise)
    assert not a.isna().any().any()


@pytest.mark.parametrize("n", HORIZONS)
@pytest.mark.parametrize("index", [0, 492, 493, 500])
def test_calcul(series, n, index):
    p, d, a = series
    f, m, var = fenetre(p, d.Date[index], n)
    assert f.Date.max() == d.Date[index] < d.Target_Date[index]
    assert len(f) == n
    assert m == pytest.approx(np.log(f.IWM_Close.iloc[-1] / f.Precedente.iloc[0]) / n)
    assert var == pytest.approx(np.var(f.Rendement, ddof=1))
    assert np.sqrt(var) == pytest.approx(a[f"Vol_{n}"][index])
    assert f.Ecart.sum() == pytest.approx(0)
    if index == 0:
        assert f.Date.iloc[0].year == 2022


def test_avant_apres(series):
    p, d, a = series
    assert a.Vol_20[492] == pytest.approx(0.00910222, abs=1e-8)
    assert a.Vol_20[493] == pytest.approx(0.01356421, abs=1e-8)
    f, _, _ = fenetre(p, a.Date[493], 20)
    assert f.Carre.iloc[-1] / f.Carre.sum() == pytest.approx(0.535381, abs=1e-6)


def test_pas_de_fuite(csv, series):
    train, v, _ = csv
    p, d, a = series
    v = v.drop(columns="IWM_Return").copy()
    v.loc[v.Date >= d.Target_Date[492], "IWM_Close"] *= 1.25
    mod = historique(train, v)
    pd.testing.assert_frame_equal(p.loc[: d.Date[492]], mod.loc[: d.Date[492]])
    assert mod.loc[d.Date[493], "Vol_20"] != a.Vol_20[493]


@pytest.mark.parametrize("col", ["Date", "Target_Date", "Sigma", "ES_95", "VaR_99"])
def test_archive_invalide(csv, col):
    _, v, ref = csv
    t = ref.copy()
    t.loc[0, col] = (
        t.loc[1, col] if col in ("Date", "Target_Date") else (np.nan if col == "VaR_99" else -1)
    )
    with pytest.raises(ValueError):
        synthese(v, t)


def test_refus_divergence(csv, series):
    train, v, _ = csv
    p, d, a = series
    with pytest.raises(ValueError):
        glissantes(p, d.assign(IWM_Vol_20=0))
    with pytest.raises(ValueError):
        historique(train.tail(59), v)
    with pytest.raises(ValueError):
        historique(train, v.assign(IWM_Return=0))
    with pytest.raises(ValueError):
        fenetre(p, a.Date[0], 7)


def test_depassement_strict(csv, series):
    _, v, ref = csv
    _, d, _ = series
    t = ref.copy()
    t.loc[492, "VaR_95"] = d.Perte[492]
    t.loc[492, "ES_95"] = d.Perte[492]
    assert not synthese(v, t).Depassement_95[492]

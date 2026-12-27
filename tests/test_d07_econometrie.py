"""D07 · Alignement des dates, ordres D03 et prévisions sans information future."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.econometrie import (
    FAMILLES,
    ORDRES,
    SAISONS,
    configuration,
    donnees,
    ajuster,
    prevoir_un_pas,
    entrainer,
)

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture()
def jeux():
    dossier = RACINE / "data/processed/econometric_splits"
    return [
        pd.read_csv(dossier / f"{n}.csv", parse_dates=["Date"]) for n in ("train", "validation")
    ]


@pytest.mark.parametrize("famille", FAMILLES)
def test_essai_sur_dates_communes(jeux, famille):
    t, v = jeux
    choix = ORDRES[0] if famille == "ARIMA" else SAISONS[0]
    e = entrainer(t, v, famille, choix)
    assert e["n"] == 1257 and len(e["previsions"]) == 501
    assert e["base"].Target_Date.iloc[0] == pd.Timestamp("2023-01-04")
    assert e["base"].Target_Date.iloc[-1] == pd.Timestamp("2024-12-31")
    assert np.isfinite(e["previsions"]).all() and np.isfinite([e["aic"], e["bic"]]).all()
    assert len(e["parametres"]) >= 2
    if famille == "ARIMA":
        fichier = RACINE / "reports/econometrics/results/arima_validation_forecasts.csv"
        d03 = pd.read_csv(fichier, parse_dates=["Date"]).set_index("Date")
        ref = d03.loc[e["base"].Target_Date, "Predicted_Return"]
        np.testing.assert_allclose(e["previsions"], ref, rtol=0, atol=1e-5)


@pytest.mark.parametrize("famille", FAMILLES)
def test_prevision_avant_observation(jeux, famille):
    t, v = jeux
    choix = ORDRES[0] if famille == "ARIMA" else SAISONS[0]
    _, yt, yv, xt, xv = donnees(t, v, famille)
    modele = ajuster(yt, xt, *configuration(famille, choix))
    x = xv[:8] if xv is not None else None
    y = yv[:8].copy()
    p = prevoir_un_pas(modele, y, x)
    # Le rendement réalisé de la cinquième séance ne doit pas affecter sa propre prévision.
    modifie = y.copy()
    modifie[4:] += 0.1
    q = prevoir_un_pas(modele, modifie, x)
    np.testing.assert_allclose(p[:5], q[:5], rtol=0, atol=1e-11)
    assert not np.allclose(p[5:], q[5:])
    # Comparaison avec la boucle prévision puis mise à jour du D03.
    for i in range(3):
        ex = x[i : i + 1] if x is not None else None
        prev = modele.forecast(steps=1, exog=ex)
        assert float(prev[0]) == pytest.approx(p[i], abs=1e-9)
        modele = modele.append(y[i : i + 1], exog=ex, refit=False)


def test_spy_non_retarde_refuse(jeux):
    t, v = jeux
    v["SPY_Return_lag1"] = v.SPY_Return
    with pytest.raises(ValueError, match="SPY_Return_lag1"):
        donnees(t, v, "SARIMAX")


def test_refus_recouvrement(jeux):
    t, v = jeux
    t.loc[t.index[-1], "Date"] = v.Date.iloc[0]
    with pytest.raises(ValueError, match="Train"):
        donnees(t, v, "ARIMA")


def test_refus_rendement_incoherent(jeux):
    t, v = jeux
    v.loc[0, "IWM_Return"] += 0.1
    with pytest.raises(ValueError, match="rendements IWM"):
        donnees(t, v, "SARIMA")


def test_refus_hors_grille():
    with pytest.raises(ValueError, match="grille"):
        configuration("ARIMA", (1, 1, 1))

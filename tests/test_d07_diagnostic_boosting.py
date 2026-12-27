"""Vérifie le diagnostic sans entraîner de modèle et sans lire de jeu Test."""

import numpy as np
import pandas as pd
import pytest

from ui_b02.diagnostic_boosting import diagnostiquer
from ui_b02.vue_boosting import figure_erreurs, libelle_etape


def courbe(v, t=(6, 5, 4)):
    return pd.DataFrame({"Arbres": range(len(v)), "MAE_Validation": v, "MAE_Train": t})


def test_minimum_interieur_sans_modification():
    d = courbe([4, 2, 3])
    avant = d.copy()
    b = diagnostiquer(d, "MAE")
    assert (b.etape, b.minimum, b.fin, b.total) == (1, 2, 3, 2)
    assert b.hausse_relative == pytest.approx(50)
    assert "Surapprentissage possible" in b.message
    assert libelle_etape(b.etape) == "Après 1 arbre"
    pd.testing.assert_frame_equal(d, avant)


def test_deux_mesures_independantes():
    d = courbe([4, 2, 3])
    d["RMSE_Validation"] = [5, 6, 7]
    d["RMSE_Train"] = [9, 8, 7]
    assert diagnostiquer(d, "MAE").etape == 1
    b = diagnostiquer(d, "RMSE")
    assert b.etape == 0 and "moyenne" in libelle_etape(b.etape)
    assert b.hausse_relative == pytest.approx(40)


def test_premier_ex_aequo_et_fin_au_minimum():
    b = diagnostiquer(courbe([2, 4, 2]), "MAE")
    assert b.etape == 0 and b.hausse_relative == 0 and "retrouve" in b.message


def test_minimum_nul():
    b = diagnostiquer(courbe([1, 0, 2]), "MAE")
    assert b.hausse_relative is None


def test_comparaison_depuis_le_minimum():
    b = diagnostiquer(courbe([3, 2, 4], [6, 3, 4]), "MAE")
    assert "Surapprentissage possible" not in b.message


def test_fin_optimale():
    b = diagnostiquer(courbe([3, 2, 1]), "MAE")
    assert b.etape == b.total and "dernière étape" in b.message


def test_precision_avant_arrondi():
    b = diagnostiquer(courbe([1.000000001, 1, 1.02]), "MAE")
    assert b.etape == 1


@pytest.mark.parametrize("v", [[1, np.inf, 3], [np.nan, 3, 1], [1, 2, -3]])
def test_valeurs_invalides(v):
    with pytest.raises(ValueError):
        diagnostiquer(courbe(v), "MAE")


@pytest.mark.parametrize("v,k", [([1, 2, 3], 0), ([2, 1, 3], 1), ([3, 2, 1], 2)])
def test_reperes_des_deux_graphiques(v, k):
    d = courbe(v)
    fig = figure_erreurs(d, "MAE", diagnostiquer(d, "MAE"))
    assert [(s.x0, s.x1) for s in fig.layout.shapes] == [(k, k), (k, k)]
    assert [tr.y[0] for tr in fig.data if tr.mode == "markers"] == [6 - k, v[k]]
    assert fig.layout.annotations[-1].x == k

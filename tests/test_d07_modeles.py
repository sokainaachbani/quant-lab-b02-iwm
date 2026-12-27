"""Contrôles du laboratoire. Aucun téléchargement ni accès au jeu Test."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ui_b02.comparaison import (
    RF,
    NOMS,
    calendrier,
    aligner,
    scores,
    previsions_ml,
    references,
    entrainer_ridge,
)

ROOT = Path(__file__).resolve().parents[1]


def lire(nom):
    d = pd.read_csv(ROOT / nom)
    for c in ["Date", "Target_Date"]:
        if c in d:
            d[c] = pd.to_datetime(d[c])
    return d


@pytest.fixture
def donnees():
    v = lire("data/processed/econometric_splits/validation.csv")
    rf = lire("reports/risk_ml/B02_RF_GARCH_validation.csv")
    return calendrier(v), rf


def test_rf_et_dates(donnees):
    b, rf = donnees
    p = aligner(b, rf.iloc[::-1], {"Prevision": RF})
    s = scores(b.Realise, p).loc[RF]
    assert len(b) == 501 and s["Sens correct"] == 266
    assert s.MAE == pytest.approx(0.009933, abs=5e-7)
    assert s.RMSE == pytest.approx(0.012802, abs=5e-7)
    assert b.Target_Date.iloc[0] == pd.Timestamp("2023-01-04")


def test_decalage_refuse(donnees):
    b, rf = donnees
    rf["Date"] = rf.Target_Date
    with pytest.raises(ValueError, match="précéder"):
        aligner(b, rf, {"Prevision": RF})


def test_cible_manquante(donnees):
    b, rf = donnees
    with pytest.raises(ValueError, match="cibles"):
        aligner(b, rf.iloc[1:], {"Prevision": RF})


def test_econometrie_date_cible(donnees):
    b, rf = donnees
    t = lire("data/processed/econometric_splits/validation.csv")
    t["Predicted_Return"] = np.arange(len(t))
    t["Actual_Return"] = t.IWM_Return
    r = aligner(b, t, {"Predicted_Return": "demo"}, True)
    np.testing.assert_array_equal(r["demo"], np.arange(1, 502))


def test_donnees_risque_deux_variantes(donnees):
    b, rf = donnees
    # Série de test contrôlée pour vérifier le format et éviter de compter deux fois un modèle.
    essai = pd.concat(
        [
            rf.assign(Modele=m, Risque=r)
            for r in ["ARCH(1)", "GARCH(1,1)"]
            for m in ["random_forest", "ridge"]
        ],
        ignore_index=True,
    )
    p = previsions_ml(b, essai, rf.Prevision)
    assert list(p) == ["Ridge"]
    with pytest.raises(ValueError, match="D06"):
        previsions_ml(b, essai, rf.Prevision + 0.01)


def test_les_references_utilisent_le_passe():
    t = pd.DataFrame(
        {
            "Date": pd.bdate_range("2022-10-03", periods=25),
            "IWM_Return_Current": np.arange(25) / 10000,
            "Target_Date": pd.bdate_range("2022-10-04", periods=25),
            "Target": np.arange(1, 26) / 10000,
        }
    )
    v = pd.DataFrame(
        {
            "Date": pd.bdate_range("2023-01-03", periods=3),
            "IWM_Return_Current": [0.001, 0.002, 0.003],
        }
    )
    avant = references(t, v)
    v.loc[2, "IWM_Return_Current"] = 0.054
    apres = references(t, v)
    for nom in avant:
        np.testing.assert_allclose(avant[nom][:2], apres[nom][:2])


def test_ridge_train_seul(donnees):
    b, _ = donnees
    chemin = "data/processed/ml_splits/"
    train = lire(chemin + "train_features.csv")
    val = lire(chemin + "validation_features.csv")
    p = entrainer_ridge(b, train, val, 1000.0)
    assert len(p) == 501 and np.isfinite(p).all()
    train.loc[train.index[-1], "Target_Date"] = b.Date.iloc[0]
    with pytest.raises(ValueError, match="Séparation"):
        entrainer_ridge(b, train, val, 1000.0)


def test_cinq_references_d05(donnees):
    b, _ = donnees
    chemin = "data/processed/ml_splits/"
    pred = references(lire(chemin + "train_features.csv"), lire(chemin + "validation_features.csv"))
    assert len(pred) == 5
    assert scores(b.Realise, pred).loc["Moyenne historique", "Sens correct"] == 262
    fichier = "results/ml/baselines/baselines_validation_predictions.csv"
    if (ROOT / fichier).is_file():
        enregistrees = aligner(b, lire(fichier), NOMS)
        for nom in pred:
            np.testing.assert_allclose(pred[nom], enregistrees[nom], atol=1e-10)


def test_moyenne_cible_et_fenetres_d05():
    """Repères de la première décision du D05 après correction de la moyenne."""
    chemin = "data/processed/ml_splits/"
    train = lire(chemin + "train_features.csv")
    val = lire(chemin + "validation_features.csv")
    pred = references(train, val)
    np.testing.assert_allclose(pred["Moyenne historique"], train.Target.mean(), rtol=0, atol=1e-12)
    assert pred["Moyenne historique"][0] == pytest.approx(0.00013665933168910136, abs=1e-12)
    assert pred["Moyenne mobile 5"][0] == pytest.approx(0.00033067350722385224, abs=1e-12)
    assert pred["Moyenne mobile 20"][0] == pytest.approx(-0.0033942130044740046, abs=1e-12)
    # La cible de validation ne doit jamais servir à calculer une référence.
    val["Target"] = 100.0
    autres = references(train, val)
    for nom in pred:
        np.testing.assert_array_equal(autres[nom], pred[nom])


def test_cible_train_dans_validation_refusee():
    chemin = "data/processed/ml_splits/"
    train = lire(chemin + "train_features.csv")
    val = lire(chemin + "validation_features.csv")
    train.loc[train.index[-1], "Target_Date"] = val.Date.min()
    with pytest.raises(ValueError, match="dates cibles"):
        references(train, val)

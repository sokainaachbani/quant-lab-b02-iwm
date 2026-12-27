"""Contrôles du MLP D05 et du parcours interactif D07, sur Train et Validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui_b02.comparaison import aligner, calendrier, scores
from ui_b02.lineaires import MANIFESTE
from ui_b02.mlp import OPTUNA, POIDS, REFERENCE, calculer, contributions, reglages

ROOT = Path(__file__).resolve().parents[1]


def lire(path):
    df = pd.read_csv(ROOT / path)
    for c in ("Date", "Target_Date"):
        if c in df:
            df[c] = pd.to_datetime(df[c])
    return df


@pytest.fixture(scope="module")
def donnees():
    base = calendrier(lire("data/processed/econometric_splits/validation.csv"))
    train = lire("data/processed/ml_splits/train_features.csv")
    val = lire("data/processed/ml_splits/validation_features.csv")
    cfg = reglages((ROOT / MANIFESTE).read_text(encoding="utf-8-sig"), lire(OPTUNA))
    return base, train, val, cfg


@pytest.fixture(scope="module", params=[False, True], ids=["local", "gele"])
def essai(request, donnees):
    return calculer(*donnees, fichier=ROOT / POIDS if request.param else None)


def test_protocole(donnees):
    cfg = donnees[-1]
    assert cfg["epochs"] == [1, 2, 1, 1, 1]
    assert cfg["final"] == np.median(cfg["epochs"]) == 1
    assert cfg["params"]["batch_size"] == 32
    assert cfg["params"]["hidden_layers"] == "64-32"


def test_mauvaise_mediane():
    tab = lire(OPTUNA)
    tab.loc[tab.Model == "mlp", "Best_Epochs"] = "[1, 3, 3, 3, 2]"
    with pytest.raises(ValueError, match="Optuna"):
        reglages((ROOT / MANIFESTE).read_text(encoding="utf-8-sig"), tab)


def test_dates(donnees):
    b, t, v, cfg = donnees
    with pytest.raises(ValueError, match="cibles"):
        calculer(b, t, v.iloc[:-1], cfg)


def test_checkpoint_incorrect(donnees, tmp_path):
    f = tmp_path / "invalide.pt"
    f.write_bytes(b"modele different")
    with pytest.raises(ValueError, match="diffère"):
        calculer(*donnees, fichier=f)


def test_previsions_d05(essai, donnees):
    b = donnees[0]
    attendu = aligner(b, lire(REFERENCE), {"Predicted_Return": "MLP"})["MLP"]
    np.testing.assert_allclose(essai["previsions"], attendu, rtol=0, atol=1e-8)
    s = scores(b.Realise, {"MLP": essai["previsions"]}).loc["MLP"]
    assert s["Sens correct"] == 255
    assert s.MAE == pytest.approx(0.0100242736666, abs=1e-8)
    assert s.RMSE == pytest.approx(0.012909534, abs=1e-8)


def test_standardisation_train(essai, donnees):
    b, t, v, cfg = donnees
    noms = essai["noms"]
    x = t[noms].to_numpy()
    assert len(noms) == 30 and "Target" not in noms
    z = (v[noms].to_numpy() - x.mean(axis=0)) / x.std(axis=0)
    np.testing.assert_allclose(essai["activations"][0], z, atol=1e-6, rtol=1e-6)
    assert essai["moyenne"] == pytest.approx(t.Target.mean())
    assert essai["ecart"] == pytest.approx(t.Target.std(ddof=0))


def test_architecture_et_relu(essai):
    assert [a.shape for a in essai["activations"]] == [(501, n) for n in [30, 64, 32, 1]]
    assert (
        sum(w.size + b.size for w, b in zip(essai["poids"], essai["biais"]))
        == essai["parametres"]
        == 4097
    )
    for k, actifs in [(0, 30), (1, 15)]:
        h = essai["activations"][k + 1]
        np.testing.assert_array_equal(h, np.maximum(essai["sommes"][k], 0))
        assert np.count_nonzero(h[0]) == actifs
    np.testing.assert_array_equal(essai["sommes"][2], essai["activations"][-1])
    assert essai["activations"][-1][0, 0] < 0
    y = essai["activations"][-1][:, 0].astype(float) * essai["ecart"] + essai["moyenne"]
    np.testing.assert_allclose(y, essai["previsions"], atol=1e-10, rtol=0)


def test_produits(essai):
    for i in (0, 242, 500):
        for k in range(3):
            for j in (0, len(essai["biais"][k]) - 1):
                df = contributions(essai, i, k, j)
                assert df.Produit.abs().is_monotonic_decreasing
                assert len(df) == [30, 64, 32][k]
                np.testing.assert_allclose(df.Valeur * df.Poids, df.Produit)
                assert df.Produit.sum() + essai["biais"][k][j] == pytest.approx(
                    essai["sommes"][k][i, j], abs=2e-6
                )


def test_hors_limites(essai):
    for idx in [(-1, 0, 0), (501, 0, 0), (2, 1, 32), (1, 2, 1), (0, 3, 0)]:
        with pytest.raises(ValueError):
            contributions(essai, *idx)


def test_pertes(essai):
    d = essai["pertes"]
    if "gelé" in essai["nom"]:
        assert d is None
        return
    assert d.Lot.tolist() == list(range(1, 40))
    assert d.Observations.tolist() == [32] * 38 + [21]
    assert np.isfinite(d.MSE_standardisee).all() and (d.MSE_standardisee >= 0).all()
    assert d.MSE_standardisee.iloc[0] == pytest.approx(0.778126, abs=1e-5)


def test_independance_validation(donnees):
    b, t, v, cfg = donnees
    b = b.copy()
    b.loc[500, "Realise"] += 1
    e = calculer(b, t, v.iloc[::-1].drop(columns=["Target"]), cfg)
    reference = lire(REFERENCE)
    np.testing.assert_allclose(e["previsions"], reference.Predicted_Return, rtol=0, atol=1e-8)

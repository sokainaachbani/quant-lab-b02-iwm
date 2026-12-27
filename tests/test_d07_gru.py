"""Contrôles du panneau GRU sans accès au jeu Test."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ui_b02.lineaires import MANIFESTE
from ui_b02.mlp import OPTUNA
from ui_b02.comparaison import calendrier, aligner, RF
from ui_b02.gru import NOM, bilan, calculer, donnees, fenetre, memoire, reglages

ROOT = Path(__file__).resolve().parents[1]


def lire(f):
    t = pd.read_csv(ROOT / f)
    for c in ("Date", "Target_Date"):
        if c in t:
            t[c] = pd.to_datetime(t[c])
    return t


@pytest.fixture(scope="module")
def fichiers():
    base = calendrier(lire("data/processed/econometric_splits/validation.csv"))
    t, v = [
        lire("data/processed/ml_splits/" + n + "_features.csv") for n in ("train", "validation")
    ]
    cfg = reglages((ROOT / MANIFESTE).read_text(encoding="utf-8-sig"), lire(OPTUNA))
    return base, t, v, cfg


@pytest.fixture(scope="module")
def essai(fichiers):
    return calculer(*fichiers)


def test_reglages(fichiers):
    cfg = fichiers[-1]
    assert cfg["epochs"] == [27, 16, 1, 6, 8]
    assert cfg["final"] == 8 and cfg["params"]["sequence_length"] == 30


def test_decoupages_incompatibles():
    table = lire(OPTUNA)
    table.loc[table.Model == "gru", "Best_Epochs"] = "[1, 1, 1, 1, 2]"
    with pytest.raises(ValueError, match="Optuna"):
        reglages((ROOT / MANIFESTE).read_text(encoding="utf-8-sig"), table)


def test_taille(essai):
    assert essai["n"] == 1208 and essai["seq"].shape == (501, 30, 30)
    assert all(z.shape == (501, 30, 32, 6) for z in essai["etats"])
    assert np.isfinite(essai["seq"]).all()


def test_reference_et_bilan(essai):
    base = essai["base"]
    table = lire("reports/risk_ml/volatilite_validation.csv")
    pred = {}
    for code, nom in [("mlp", "MLP"), ("random_forest", RF), ("gru", "GRU"), ("lstm", "LSTM")]:
        pred.update(
            aligner(
                base,
                table[(table.Modele == code) & (table.Risque == "GARCH(1,1)")],
                {"Prevision": nom},
            )
        )
    np.testing.assert_allclose(essai["previsions"], pred["GRU"], atol=1e-8, rtol=0)
    d = bilan(base, essai, pred)
    assert d.index.tolist() == [NOM, "LSTM", "MLP", RF]
    assert d["Hausses prévues"].tolist() == [242, 481, 60, 251]
    assert d["Sens correct"].tolist() == [249, 266, 255, 266]
    assert d["Hausses trouvées"].tolist() == [126, 254, 38, 139]
    assert d["Baisses trouvées"].tolist() == [123, 12, 217, 127]
    assert d.loc[NOM, "Score équilibré (%)"] == pytest.approx(50 * (126 / 262 + 123 / 239))
    assert d.loc[NOM, "MAE"] == pytest.approx(0.009987267, abs=1e-8)
    assert d.loc[NOM, "RMSE"] == pytest.approx(0.012849264, abs=1e-8)


def test_premiere_sequence(essai):
    b, z = fenetre(essai, 0)
    assert b.index[0] == pd.Timestamp("2022-11-18")
    assert b.index[-2] == pd.Timestamp("2022-12-30")
    assert z.index[-1] == pd.Timestamp("2023-01-03")
    assert "Target" not in b and "Target_Date" not in b
    assert essai["base"].Target_Date.iloc[0] == pd.Timestamp("2023-01-04")


def test_ordre_et_horizon(essai):
    for i in range(501):
        b, z = fenetre(essai, i)
        assert b.shape == (30, 30)
        assert z.index.is_monotonic_increasing and z.index.is_unique
        assert b.index[-1] == essai["base"].Date.iloc[i] < essai["base"].Target_Date.iloc[i]
    np.testing.assert_array_equal(essai["seq"][:-1, 1:], essai["seq"][1:, :-1])


def test_standardisation_train(essai, fichiers):
    _, t, _, _ = fichiers
    b, z = fenetre(essai, 0)
    x = t[b.columns].to_numpy()
    np.testing.assert_allclose(z, (b - x.mean(0)) / x.std(0), atol=1e-6)
    assert essai["moyenne"] == pytest.approx(t.Target.iloc[29:].mean())
    assert essai["ecart"] == pytest.approx(t.Target.iloc[29:].std(ddof=0))


@pytest.mark.parametrize("c", [0, 1])
def test_recurrence(essai, c):
    a = essai["etats"][c]
    assert np.isfinite(a).all()
    r, z, xn, hn, n, h = [a[:, :, :, j] for j in range(6)]
    for porte in (r, z):
        assert (porte >= 0).all() and (porte <= 1).all()
    np.testing.assert_allclose(n, np.tanh(xn + r * hn), atol=2e-7)
    np.testing.assert_allclose(h[:, 0], (1 - z[:, 0]) * n[:, 0], atol=1e-7)
    np.testing.assert_allclose(
        h[:, 1:], z[:, 1:] * h[:, :-1] + (1 - z[:, 1:]) * n[:, 1:], atol=1e-6
    )
    d = memoire(essai, 500, c, 31)
    assert d.Precedent.iloc[0] == 0 and len(d) == 30
    np.testing.assert_allclose(d.Conserve + d.Ajout, d.Etat_cache, atol=1e-6)


def test_projection(essai):
    h = essai["etats"][1][:, -1, :, -1]
    y = (h.astype(float) @ essai["poids"] + essai["biais"]) * essai["ecart"] + essai["moyenne"]
    np.testing.assert_allclose(y, essai["previsions"], atol=1e-8, rtol=0)


def test_pertes(essai):
    d = essai["pertes"]
    assert d.Mise_a_jour.tolist() == list(range(1, 81))
    assert (d.MSE >= 0).all() and np.isfinite(d.MSE).all()
    for k in range(1, 9):
        assert d[d.Epoque == k].Fenetres.tolist() == [128] * 9 + [56]


@pytest.mark.parametrize("idx", [(-1, 0, 0), (501, 0, 0), (0, 2, 0), (0, 1, 32)])
def test_indices(essai, idx):
    with pytest.raises(ValueError):
        memoire(essai, *idx)


def test_date_absente(fichiers):
    b, t, v, _ = fichiers
    with pytest.raises(ValueError, match="cibles"):
        donnees(b, t, v.iloc[1:])


def test_desaccord_variables(fichiers):
    b, t, v, _ = fichiers
    v = v.copy()
    v.loc[4, "SPY_Lag_1"] += 1
    with pytest.raises(ValueError, match="variables"):
        donnees(b, t, v)


def test_independance_validation(fichiers, essai):
    b, t, v, cfg = fichiers
    b = b.copy()
    b.loc[500, "Realise"] += 1
    autre = calculer(b, t, v.drop(columns="Target").iloc[::-1], cfg)
    np.testing.assert_allclose(autre["previsions"], essai["previsions"], rtol=0, atol=1e-8)


def test_dates_et_poids_des_lots(essai):
    d = essai["pertes"]
    assert d.groupby("Epoque").Fenetres.sum().tolist() == [1208] * 8
    assert d.groupby("Epoque").Lot.max().tolist() == [10] * 8
    assert essai["previsions"][0] == pytest.approx(-0.00063991, abs=1e-8)


def test_bilan_zeros():
    b = pd.DataFrame({"Realise": [1.0, -1.0, 1.0, -1.0]})
    d = bilan(b, {"previsions": [1.0, 0.0, -1.0, -1.0]}, {})
    assert d.loc[NOM, "Sens correct"] == 2
    assert d.loc[NOM, "Score équilibré (%)"] == 50
    assert d.loc[NOM, "Hausses prévues"] == 1
    assert d.loc[NOM, "Baisses prévues"] == 2


def test_un_seul_sens_observe():
    b = pd.DataFrame({"Realise": [1.0, 2.0]})
    d = bilan(b, {"previsions": [1.0, 1.0]}, {})
    assert pd.isna(d.loc[NOM, "Score équilibré (%)"])

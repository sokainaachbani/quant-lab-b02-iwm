"""Contrôles du risque ML et des données de validation destinées au D06."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2, t

from src.calculate_var_es_ml import calculer_risque
from src.forecast_volatility_ml import prevoir_sigma
from src.ml_common import ROOT, load_xy
from src.risk import kupiec_pof_test


DOSSIER = ROOT / "reports" / "risk_ml"
DATES = ["Date", "Target_Date"]
MESURES = ["Prevision", "Sigma", "VaR_95", "ES_95", "VaR_99", "ES_99"]


def lire(nom):
    return pd.read_csv(DOSSIER / nom, parse_dates=DATES)


def test_variance_en_pourcentage_et_sigma_en_decimal():
    p = SimpleNamespace(Derniere_variance_pct2=1.0, Omega_pct2=0.1, Alpha=0.2, Beta=0.7)
    # Le raccordement donne 1. La séance suivante donne 0.1 + 0.2 * 4 + 0.7.
    np.testing.assert_allclose(prevoir_sigma(p, 0.01, [-0.02]), [np.sqrt(1.6) / 100])


def test_un_choc_futur_ne_change_pas_les_previsions_passees():
    p = SimpleNamespace(Derniere_variance_pct2=1.0, Omega_pct2=0.1, Alpha=0.2, Beta=0.7)
    initial = prevoir_sigma(p, 0.01, [0.02, -0.01, 0.01])
    choc = prevoir_sigma(p, 0.01, [0.02, -0.01, 0.15])
    np.testing.assert_allclose(initial[:2], choc[:2])
    assert choc[2] > initial[2]


def test_var_es_student_par_integration():
    mu, sigma, nu = 0.001, 0.015, 8.0
    loi = t(df=nu, loc=mu, scale=sigma * np.sqrt((nu - 2) / nu))
    for niveau in (95, 99):
        var, es = calculer_risque(mu, sigma, nu, niveau)
        quantile = loi.ppf(1 - niveau / 100)
        moyenne = loi.expect(lambda r: r, ub=quantile, conditional=True)
        np.testing.assert_allclose([var, es], [-quantile, -moyenne], rtol=1e-6)


def test_kupiec_cas_limites():
    for k in (0, 1, 20):
        resultat = kupiec_pof_test(np.arange(20) < k, 0.95)
        assert resultat["Actual_Breaches"] == k
        assert 0 <= resultat["Kupiec_p_value"] <= 1
        if k == 1:
            np.testing.assert_allclose(resultat["Kupiec_p_value"], 1, atol=1e-6)


def test_calendrier_et_risque_des_22_series():
    df = lire("var_es_validation.csv")
    _, _, dates = load_xy("validation")
    assert len(dates) == 501 and df.Modele.nunique() == 11
    assert set(df.Risque) == {"ARCH(1)", "GARCH(1,1)"}
    groupes = df.groupby(["Modele", "Risque"])
    assert groupes.ngroups == 22 and len(df) == 11022
    for _, g in groupes:
        pd.testing.assert_frame_equal(g[DATES].reset_index(drop=True), dates)
    assert np.isfinite(df[MESURES].to_numpy()).all()
    assert (df.Sigma > 0).all()
    assert (df.VaR_99 >= df.VaR_95).all() and (df.ES_99 >= df.ES_95).all()
    for niveau in (95, 99):
        assert (df[f"ES_{niveau}"] >= df[f"VaR_{niveau}"]).all()


def test_44_couvertures_sur_rendements_cibles():
    df = lire("var_es_validation.csv")
    _, y, dates = load_xy("validation")
    bilan = pd.read_csv(DOSSIER / "backtest_var_validation.csv")
    bilan = bilan.set_index(["Modele", "Risque", "Niveau"])
    assert bilan.index.is_unique
    assert len(bilan) == 44
    for (nom, risque), g in df.groupby(["Modele", "Risque"]):
        g = dates.assign(perte=-y.to_numpy()).merge(g, on=DATES, validate="one_to_one")
        assert len(g) == len(y)
        for niveau in (95, 99):
            ligne = bilan.loc[(nom, risque, niveau)]
            k = int((g.perte > g[f"VaR_{niveau}"]).sum())
            n, p = len(g), (100 - niveau) / 100
            assert k == ligne.Observes
            np.testing.assert_allclose(ligne.Attendus, n * p)
            lr = 2 * (binom.logpmf(k, n, k / n) - binom.logpmf(k, n, p))
            np.testing.assert_allclose(ligne.Kupiec_p, chi2.sf(max(0, lr), 1), atol=1e-7)


def test_export_d06_sans_realisation_et_avec_seuil_train():
    export = lire("B02_RF_GARCH_validation.csv")
    assert list(export) == DATES + MESURES + ["IWM_Vol_20", "Regime"]
    train, _, _ = load_xy("train")
    val, _, dates = load_xy("validation")
    pd.testing.assert_frame_equal(export[DATES], dates)
    df = lire("var_es_validation.csv")
    rf = df[(df.Modele == "random_forest") & (df.Risque == "GARCH(1,1)")]
    pd.testing.assert_frame_equal(export[DATES + MESURES], rf[DATES + MESURES].reset_index(drop=True))
    np.testing.assert_allclose(export.IWM_Vol_20, val.IWM_Vol_20)
    attendu = np.where(val.IWM_Vol_20 > train.IWM_Vol_20.median(), "High", "Low")
    np.testing.assert_array_equal(export.Regime, attendu)
    assert export.Regime.value_counts().to_dict() == {"Low": 323, "High": 178}


def test_execution_a_la_seance_suivante():
    export = lire("B02_RF_GARCH_validation.csv")
    prix = pd.read_csv(ROOT / "data/processed/econometric_splits/validation.csv",
                       parse_dates=["Date"]).sort_values("Date")
    assert prix.Date.is_unique and (export.Date < export.Target_Date).all()
    np.testing.assert_array_equal(export.Date, prix.Date.iloc[:-1])
    np.testing.assert_array_equal(export.Target_Date, prix.Date.iloc[1:])
    cours = prix[["IWM_Open", "IWM_Close"]].to_numpy()
    assert np.isfinite(cours).all() and (cours > 0).all()

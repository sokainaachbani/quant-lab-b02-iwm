"""Vérifications hors ligne de la page Marché et des contrôles d'actualisation."""

from pathlib import Path

import pandas as pd
import pytest

from ui_b02.donnees_marche import CHAMPS, alertes, telecharger, verifier_cours

RACINE = Path(__file__).resolve().parents[1] / "data/processed/econometric_splits"


def reference():
    return verifier_cours(pd.read_csv(RACINE / "validation.csv"), "Validation")


def test_validation_d02():
    d = reference()
    assert len(d) == 502
    assert d.Date.is_monotonic_increasing
    assert round(d.IWM_Close.iloc[-1], 2) == 217.03


def test_train_si_present():
    fichier = RACINE / "train.csv"
    if not fichier.exists():
        pytest.skip("Train facultatif dans la démo")
    d = verifier_cours(pd.read_csv(fichier), "Train")
    assert len(d) == 1257
    assert pd.Timestamp("2020-03-16") in set(alertes(d, "IWM").Date)


@pytest.mark.parametrize(
    "champ,valeur",
    [
        ("Date", pd.Timestamp("2025-01-02")),
        ("SPY_Close", float("nan")),
        ("IWM_Volume", -1),
        ("IWM_Low", 100000),
    ],
)
def test_refus_donnee_invalide(champ, valeur):
    d = reference()
    d.loc[0, champ] = valeur
    with pytest.raises(ValueError):
        verifier_cours(d, "Validation")


def test_refus_doublon():
    d = reference()
    with pytest.raises(ValueError):
        verifier_cours(pd.concat([d, d.iloc[[1]]]), "Validation")


def test_actualisation_simulee():
    ref = reference()
    avant = ref.copy()

    def simuler(actif, **options):
        assert options["start"] == "2023-01-03"
        assert options["end"] == "2025-01-01"  # Borne exclue.
        assert options["auto_adjust"]
        t = ref.set_index("Date")[[f"{actif}_{c}" for c in CHAMPS]]
        t.columns = pd.MultiIndex.from_product([CHAMPS, [actif]])
        return t

    actualise, _ = telecharger("Validation", ref, simuler)
    pd.testing.assert_frame_equal(ref, avant)
    pd.testing.assert_frame_equal(actualise, ref)


def test_pas_de_synchronisation_silencieuse():
    ref = reference()

    def incomplet(actif, **options):
        t = ref.set_index("Date")[[f"{actif}_{c}" for c in CHAMPS]]
        t.columns = list(CHAMPS)
        return t if actif == "IWM" else t.iloc[1:]

    with pytest.raises(ValueError, match="SPY"):
        telecharger("Validation", ref, incomplet)

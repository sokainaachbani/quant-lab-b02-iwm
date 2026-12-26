import numpy as np
import pandas as pd

from src.ml_common import ROOT, load_xy
from src.risk import kupiec_pof_test


def main():

    # ========================================================
    # 1. CHARGEMENT DES PREVISIONS DE RISQUE
    # ========================================================

    dossier = ROOT / "reports/risk_ml"

    df = pd.read_csv(
        dossier / "var_es_validation.csv",
        parse_dates=["Date", "Target_Date"]
    )

    # ========================================================
    # 2. RECUPERATION DES RENDEMENTS REELS
    # ========================================================

    _, y, dates = load_xy("validation")

    cles = ["Date", "Target_Date"]

    df = df.merge(
        dates.assign(Reel=y.to_numpy()),
        on=cles,
        how="left",
        validate="many_to_one"
    )

    # Regroupement des 22 combinaisons
    groupes = df.groupby(["Modele", "Risque"])

    # Vérification de l'alignement temporel
    if (
        groupes.ngroups != 22
        or not groupes.size().eq(501).all()
        or df.duplicated(["Modele", "Risque"] + cles).any()
    ):
        raise ValueError(
            "Calendrier incomplet ou doublons."
        )

    cols = [
        "Reel", "VaR_95", "ES_95",
        "VaR_99", "ES_99"
    ]

    if not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError(
            "Rendement ou mesure de risque manquante."
        )

    # ========================================================
    # 3. BACKTESTING DE LA VAR
    # ========================================================

    lignes = []

    for (nom, risque), g in groupes:

        # Conversion des rendements en pertes
        perte = -g["Reel"]

        for niveau in (95, 99):

            # Détection des dépassements
            depasse = perte > g[f"VaR_{niveau}"]

            # Test de Kupiec
            test = kupiec_pof_test(
                depasse,
                niveau / 100
            )

            # Enregistrement des résultats
            lignes.append({
                "Modele": nom,
                "Risque": risque,
                "Niveau": niveau,

                "Attendus":
                    len(g) * (100 - niveau) / 100,

                "Observes":
                    test["Actual_Breaches"],

                "Kupiec_p":
                    test["Kupiec_p_value"],

                "Perte_moy_dep":
                    perte[depasse].mean(),

                "ES_moy_dep":
                    g.loc[depasse, f"ES_{niveau}"].mean()
            })

    # ========================================================
    # 4. SAUVEGARDE DES RESULTATS
    # ========================================================

    bilan = pd.DataFrame(lignes)

    bilan.to_csv(
        dossier / "backtest_var_validation.csv",
        index=False
    )

    print("Dimensions :", bilan.shape)

    # Exemple Random Forest
    rf = bilan[
        bilan.Modele == "random_forest"
    ]

    print(
        rf.round(5).to_string(index=False)
    )

    # Résumé des tests de Kupiec
    print("\n=== RESUME KUPIEC ===")

    print(
        bilan.groupby(
            ["Risque", "Niveau"]
        ).Kupiec_p.agg(
            lambda x: (x >= 0.05).sum()
        )
    )


if __name__ == "__main__":
    main()
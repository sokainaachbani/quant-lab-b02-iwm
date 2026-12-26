import numpy as np
import pandas as pd

from src.ml_common import ROOT
from src.risk import test_arch_effects


def main():

    # ========================================================
    # 1. CHARGEMENT DES RESIDUS
    # ========================================================

    dossier = ROOT / "reports/risk_ml"

    df = pd.read_csv(
        dossier / "residus_train.csv",
        parse_dates=["Target_Date"]
    )

    df = df.sort_values("Target_Date")

    # Garder uniquement les résidus des 11 modèles
    residus = df.drop(
        columns=["Date", "Target_Date", "Reel"]
    )

    # ========================================================
    # 2. VERIFICATION DES DONNEES
    # ========================================================

    if (df["Target_Date"].duplicated().any()
            or df["Target_Date"].isna().any()):
        raise ValueError("Dates cibles manquantes ou dupliquées.")

    if (residus.shape != (1030, 11)
            or not np.isfinite(residus.to_numpy()).all()):
        raise ValueError(
            "Vérifie les dimensions et les valeurs des résidus."
        )

    # ========================================================
    # 3. APPLICATION DU TEST ARCH-LM
    # ========================================================

    resultats = []

    for nom in residus.columns:

        test = test_arch_effects(
            residus[nom],
            lags=10
        )

        resultats.append({
            "Modele": nom,
            **test
        })

    # ========================================================
    # 4. SAUVEGARDE DES RESULTATS
    # ========================================================

    bilan = pd.DataFrame(resultats)

    bilan.to_csv(
        dossier / "arch_lm_train.csv",
        index=False
    )

    # ========================================================
    # 5. AFFICHAGE
    # ========================================================

    colonnes = [
        "Modele",
        "ARCH_LM_p_value",
        "Conclusion"
    ]

    print(bilan[colonnes].to_string(index=False))


if __name__ == "__main__":
    main()
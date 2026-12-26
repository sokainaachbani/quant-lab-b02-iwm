import numpy as np
import pandas as pd

from statsmodels.stats.diagnostic import acorr_ljungbox

from src.ml_common import ROOT
from src.risk import test_arch_effects


# ============================================================
# 1. FONCTION DU TEST DE LJUNG-BOX
# ============================================================

def ljung_box(x):

    test = acorr_ljungbox(
        x,
        lags=[10],
        return_df=True
    )

    return test["lb_pvalue"].iloc[0]


def main():

    # ========================================================
    # 2. CHARGEMENT DES RESIDUS STANDARDISES
    # ========================================================

    dossier = ROOT / "reports/risk_ml"

    df = pd.read_csv(
        dossier / "residus_standardises_train.csv",
        parse_dates=["Target_Date"],
        index_col="Target_Date"
    ).sort_index()

    # Vérification des données
    if df.shape != (1030, 22) or not np.isfinite(df.to_numpy()).all():
        raise ValueError(
            "Vérifie les dimensions et les résidus standardisés."
        )

    if df.index.has_duplicates or df.index.hasnans:
        raise ValueError("Dates cibles invalides.")

    # ========================================================
    # 3. DIAGNOSTICS DES 22 ESTIMATIONS
    # ========================================================

    lignes = []

    for colonne in df.columns:

        nom, risque = colonne.split("__")

        z = df[colonne]

        lignes.append({
            "Modele": nom,
            "Risque": risque,
            "ARCH_LM_p": test_arch_effects(
                z, lags=10
            )["ARCH_LM_p_value"],
            "LB_z_p": ljung_box(z),
            "LB_z2_p": ljung_box(z ** 2)
        })

    # ========================================================
    # 4. VERIFICATION DE LA MODELISATION DE LA VARIANCE
    # ========================================================

    bilan = pd.DataFrame(lignes)

    bilan["Variance_OK"] = (
        (bilan["ARCH_LM_p"] >= 0.05)
        &
        (bilan["LB_z2_p"] >= 0.05)
    )

    # ========================================================
    # 5. SAUVEGARDE ET AFFICHAGE
    # ========================================================

    bilan.to_csv(
        dossier / "diagnostics_train.csv",
        index=False
    )

    print(
        bilan.to_string(
            index=False,
            float_format="{:.3g}".format
        )
    )

    print(
        bilan.groupby("Risque")["Variance_OK"]
        .agg(["sum", "count"])
    )


if __name__ == "__main__":
    main()
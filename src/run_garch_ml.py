import numpy as np
import pandas as pd

from src.ml_common import ROOT
from src.models.garch import fit_garch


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

    residus = df.drop(
        columns=["Date", "Target_Date", "Reel"]
    )

    lignes = []

    # Tableau des résidus standardisés
    z = df[["Target_Date"]].copy()

    # ========================================================
    # 2. ESTIMATION ARCH ET GARCH
    # ========================================================

    for nom in residus.columns:

        for q, risque in [(0, "ARCH(1)"), (1, "GARCH(1,1)")]:

            fit = fit_garch(
                residus[nom],
                p=1,
                q=q,
                distribution="t"
            )

            # Vérification de la convergence
            if fit.convergence_flag != 0:
                raise RuntimeError(
                    f"Échec de convergence : {nom} / {risque}"
                )

            # Extraction des paramètres
            p = fit.params

            alpha = p["alpha[1]"]
            beta = p.get("beta[1]", 0.0)

            # Vérification des résidus standardisés
            if not np.isfinite(fit.std_resid).all():
                raise ValueError(
                    f"Résidus invalides : {nom} / {risque}"
                )

            # Conservation des résidus standardisés
            z[f"{nom}__{risque}"] = fit.std_resid

            # Enregistrement des résultats
            lignes.append({
                "Modele": nom,
                "Risque": risque,
                "Omega_pct2": p["omega"],
                "Alpha": alpha,
                "Beta": beta,
                "Persistance": alpha + beta,
                "Nu": p["nu"],
                "AIC": fit.aic,
                "BIC": fit.bic,
                "Derniere_variance_pct2":
                    fit.conditional_volatility[-1] ** 2
            })

    # ========================================================
    # 3. SAUVEGARDE DES RESULTATS
    # ========================================================

    bilan = pd.DataFrame(lignes)

    bilan.to_csv(
        dossier / "parametres_train.csv",
        index=False
    )

    z.to_csv(
        dossier / "residus_standardises_train.csv",
        index=False
    )

    # ========================================================
    # 4. AFFICHAGE
    # ========================================================

    print("Ajustements convergés :", len(bilan))

    cols = [
        "Modele",
        "Risque",
        "Alpha",
        "Beta",
        "Persistance",
        "AIC"
    ]

    print(bilan[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
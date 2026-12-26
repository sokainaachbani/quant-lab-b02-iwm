import json
import numpy as np
import pandas as pd

from src.ml_common import ROOT, load_xy
from src.benchmark_d05 import load_model
from src.models.registry import MODEL_SPECS
from src.models.sequence_utils import build_feature_panel


# ============================================================
# 1. PREVISION RECURSIVE DE LA VOLATILITE
# ============================================================

def prevoir_sigma(p, dernier_residu, erreurs_connues):

    # Dernière variance estimée sur Train
    h = p.Derniere_variance_pct2

    sigmas = []

    for e in np.r_[dernier_residu, erreurs_connues]:

        # Equation ARCH / GARCH
        h = (
            p.Omega_pct2
            + p.Alpha * (100 * e) ** 2
            + p.Beta * h
        )

        # Conversion en volatilité décimale
        sigmas.append(np.sqrt(h) / 100)

    # Exclusion de la première date de raccordement
    return np.array(sigmas[1:])

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def main():

    dossier = ROOT / "reports/risk_ml"

    # Paramètres ARCH et GARCH
    params = pd.read_csv(
        dossier / "parametres_train.csv"
    )

    # Derniers résidus du Train
    train = pd.read_csv(
        dossier / "residus_train.csv",
        parse_dates=["Target_Date"]
    )

    fin = train.sort_values("Target_Date").iloc[-1]

    # Données de validation
    X, y, dates = load_xy("validation")

    # Configurations des modèles optimisés
    fichier = ROOT / "models/optimized/frozen_models_manifest.json"

    configs = json.loads(
        fichier.read_text(encoding="utf-8")
    )["models"]

    # Raccordement entre Train et Validation
    panel = build_feature_panel(("train",))

    depart = panel.loc[
        [fin.Target_Date], X.columns
    ]

    # Vérification de la chronologie
    if not np.array_equal(
        dates.Target_Date.iloc[:-1],
        dates.Date.iloc[1:]
    ):
        raise ValueError(
            "Dates de validation mal alignées."
        )

    sorties = []
    scores = []

    # ========================================================
    # 3. PREVISIONS SUR VALIDATION
    # ========================================================

    for nom, config in configs.items():

        print("Prévision :", nom)

        # Chargement du modèle déjà entraîné
        modele = load_model(
            MODEL_SPECS[nom],
            ROOT / config["file"]
        )

        # Prévision de raccordement
        mu0 = modele.predict(depart)[0]

        # Prévisions des rendements
        mu = modele.predict(X)

        # Erreurs connues à la date de décision
        erreurs = (
            X["IWM_Return_Current"].to_numpy()
            - np.r_[mu0, mu[:-1]]
        )

        # Application ARCH et GARCH
        for p in params[params.Modele == nom].itertuples():

            sigma = prevoir_sigma(
                p,
                fin[nom],
                erreurs
            )

            # Vérification des volatilités
            if not np.isfinite(sigma).all() or (sigma <= 0).any():
                raise ValueError(
                    f"Volatilité invalide pour {nom}"
                )

            # Sauvegarde des prévisions
            sorties.append(
                dates.assign(
                    Modele=nom,
                    Risque=p.Risque,
                    Prevision=mu,
                    Sigma=sigma
                )
            )

            # ================================================
            # 4. EVALUATION DES PREVISIONS
            # ================================================

            e = y.to_numpy() - mu

            scores.append({
                "Modele": nom,
                "Risque": p.Risque,

                "MAE_vol": np.mean(
                    np.abs(np.abs(e) - sigma)
                ),

                "QLIKE": np.mean(
                    np.log(sigma ** 2)
                    + (e / sigma) ** 2
                )
            })

    # ========================================================
    # 5. SAUVEGARDE ET AFFICHAGE
    # ========================================================

    previsions = pd.concat(
        sorties,
        ignore_index=True
    )

    bilan = pd.DataFrame(scores)

    previsions.to_csv(
        dossier / "volatilite_validation.csv",
        index=False
    )

    bilan.to_csv(
        dossier / "scores_volatilite.csv",
        index=False
    )

    print("Dimensions :", previsions.shape)

    print(
        bilan.pivot(
            index="Modele",
            columns="Risque",
            values="QLIKE"
        ).round(4)
    )


if __name__ == "__main__":
    main()
import json
import numpy as np
import pandas as pd

from src.ml_common import ROOT, load_xy
from src.models.registry import MODEL_SPECS
from src.optimization.cross_validation import time_series_folds


# ============================================================
# 1. CALCUL DES RESIDUS SUR TRAIN
# ============================================================

def calculer_residus(nom, config, X, y, dates):

    blocs = []

    # Validation croisée chronologique
    for train, bloc in time_series_folds(len(X), n_splits=5):

        # Vérification de l'absence de fuite temporelle
        if dates["Target_Date"].iloc[train[-1]] > X.index[bloc[0]]:
            raise ValueError("Une cible future entre dans l'entraînement.")

        # Création du modèle avec les hyperparamètres optimisés
        modele = MODEL_SPECS[nom].build(
            config["hyperparameters"],
            seed=config["seed"]
        )

        # Gestion des modèles Deep Learning
        options = {}

        if config["final_epochs"]:
            options["n_epochs"] = config["final_epochs"]

        # Entraînement sur les observations passées
        modele.fit(X.iloc[train], y.iloc[train], **options)

        # Prédiction sur le bloc suivant
        previsions = modele.predict(X.iloc[bloc])

        # Calcul des résidus
        resultat = dates.iloc[bloc].copy()

        resultat["Reel"] = y.iloc[bloc].to_numpy()
        resultat["Prevision"] = previsions

        resultat["Residu"] = (
            resultat["Reel"] - resultat["Prevision"]
        )

        blocs.append(resultat)

    return pd.concat(blocs, ignore_index=True)

# ============================================================
# 2. CALCUL DES RESIDUS DES 11 MODELES
# ============================================================

if __name__ == "__main__":

    import torch
    torch.set_num_threads(1)

    # Chargement des configurations optimisées
    fichier = ROOT / "models/optimized/frozen_models_manifest.json"

    configs = json.loads(
        fichier.read_text(encoding="utf-8")
    )["models"]

    # Chargement du Train
    X, y, dates = load_xy("train")

    # Vérification des modèles disponibles
    if set(configs) != set(MODEL_SPECS):
        raise ValueError(
            "Les modèles du manifeste et du registre diffèrent."
        )

    tableau = None

    # Parcours des 11 modèles
    for i, (nom, config) in enumerate(configs.items(), start=1):

        print(f"[{i}/{len(configs)}] {nom}", flush=True)

        # Calcul des résidus
        r = calculer_residus(nom, config, X, y, dates)

        # Vérification des valeurs
        if not np.isfinite(r["Residu"]).all():
            raise ValueError(f"Résidus invalides pour {nom}")

        # Vérification de l'alignement temporel
        base = r[["Date", "Target_Date", "Reel"]]

        if tableau is None:
            tableau = base.copy()
        else:
            pd.testing.assert_frame_equal(
                tableau[base.columns], base
            )

        # Ajout des résidus du modèle
        tableau[nom] = r["Residu"]

    # ========================================================
    # 3. SAUVEGARDE DES RESIDUS
    # ========================================================

    sortie = ROOT / "reports/risk_ml/residus_train.csv"

    sortie.parent.mkdir(parents=True, exist_ok=True)

    tableau.to_csv(sortie, index=False)

    print("Dimensions :", tableau.shape)
    print("Fichier créé :", sortie)
"""Régressions par arbres du D05. Calculs indépendants de Streamlit et du disque."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from .comparaison import ML, matrices_ml, valeurs

CODES = ("decision_tree", "random_forest")


def configuration(contenu, code):
    """Valider le sous-ensemble de paramètres employé par ces deux modèles B02."""
    try:
        if code not in CODES:
            raise ValueError
        entree = json.loads(contenu)["models"][code]
        p = entree["hyperparameters"]
        limites = {
            "min_samples_split": (2, 1237),
            "min_samples_leaf": (1, 1237),
            "max_depth": (1, 30),
        }
        if code == "random_forest":
            limites["n_estimators"] = (1, 1000)
        if not isinstance(p, dict) or set(p) != set(limites) | {"max_features"}:
            raise ValueError
        for k, (mini, maxi) in limites.items():
            if type(p[k]) is not int or not mini <= p[k] <= maxi:
                raise ValueError
        if type(p["max_features"]) is not float or not 0 < p["max_features"] <= 1:
            raise ValueError
        seed = entree["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError
        return dict(p, random_state=seed)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(
            "Réglages D05 absents ou incompatibles pour cet arbre ou cette forêt."
        ) from exc


def entrainer_arbre(base, train, val, code, contenu):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    params = configuration(contenu, code)
    noms, x, y, xv = matrices_ml(base, train, val)
    if len(y) != 1237:
        raise ValueError("Le D05 B02 attend 1 237 lignes de Train.")
    if code == "decision_tree":
        modele = DecisionTreeRegressor(**params)
    else:
        modele = RandomForestRegressor(**params, n_jobs=1)
    debut = perf_counter()
    modele.fit(x, y)
    previsions = valeurs(modele.predict(xv))
    temps = perf_counter() - debut
    importances = pd.DataFrame(
        {"Variable": noms, "Importance": valeurs(modele.feature_importances_)}
    )
    importances = importances.sort_values("Importance", ascending=False, kind="stable").reset_index(
        drop=True
    )
    return dict(
        code=code,
        nom=ML[code] + " · essai D05",
        modele=modele,
        variables=noms,
        params=params,
        previsions=previsions,
        importance=importances,
        temps=temps,
        x_val=xv,
        base=base.copy(),
        n=len(y),
    )


def inspecter(essai, ligne, numero=1):
    """Une feuille d'un arbre prédit la moyenne des cibles Train qui l'ont atteinte."""
    modele = essai["modele"]
    arbres = modele.estimators_ if essai["code"] == "random_forest" else [modele]
    if not 1 <= numero <= len(arbres) or not 0 <= ligne < len(essai["x_val"]):
        raise ValueError("Séance ou numéro d’arbre hors limites.")
    arbre = arbres[numero - 1]
    x = essai["x_val"][ligne : ligne + 1]
    # Récupérer le chemin du modèle pour éviter les erreurs dues aux arrondis à l’écran.
    chemin = list(map(int, arbre.decision_path(x).indices))
    t = arbre.tree_
    etapes = []
    for i, suivant in zip(chemin, chemin[1:]):
        j = t.feature[i]
        etapes.append(
            (
                essai["variables"][j],
                float(x[0, j]),
                float(t.threshold[i]),
                suivant == t.children_left[i],
            )
        )
    return dict(
        arbre=arbre, chemin=chemin, etapes=etapes, prediction=float(t.value[chemin[-1], 0, 0])
    )

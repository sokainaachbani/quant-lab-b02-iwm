"""Régressions sur les 30 variables de B02. Aucun accès au disque."""

import json
import warnings
from time import perf_counter

import numpy as np

from .comparaison import matrices_ml, valeurs

FAMILLES_LINEAIRES = ("OLS", "Ridge", "Lasso", "Elastic Net")
EXPLICATIONS = {
    "OLS": "La régression linéaire ordinaire minimise la somme des erreurs au carré. Elle ne pénalise pas les coefficients.",
    "Ridge": "Ridge pénalise les coefficients élevés. Plus α est grand, plus la pénalisation est forte.",
    "Lasso": "Lasso peut ramener certains coefficients exactement à zéro. Les variables correspondantes ne contribuent alors plus directement à la prévision.",
    "Elastic Net": "Elastic Net associe la sélection de variables du Lasso à la pénalisation de Ridge. La part L1 règle le poids de la première composante.",
}


CODES = {"OLS": "ols", "Ridge": "ridge", "Lasso": "lasso", "Elastic Net": "elastic_net"}
MANIFESTE = "models/optimized/frozen_models_manifest.json"


def parametres_d05(contenu, famille):
    """Lire les valeurs gelées sans arrondir les nombres ni charger de modèle sérialisé."""
    try:
        manifeste = json.loads(contenu)
        modele = manifeste["models"][CODES[famille]]
        params = modele["hyperparameters"]
        attendus = set() if famille == "OLS" else {"alpha"}
        if famille == "Elastic Net":
            attendus.add("l1_ratio")
        if not isinstance(params, dict) or set(params) != attendus or modele["seed"] != 42:
            raise ValueError
        if any(
            type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in params.values()
        ):
            raise ValueError
        if params.get("l1_ratio", 0) > 1:
            raise ValueError
        return params.get("alpha"), params.get("l1_ratio")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Paramètres D05 indisponibles ou incompatibles pour {famille}.") from exc


def creer_modele(famille, alpha=None, part_l1=None):
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

    if famille not in FAMILLES_LINEAIRES:
        raise ValueError("Régression inconnue.")
    if famille == "OLS":
        if alpha is not None or part_l1 is not None:
            raise ValueError("OLS s’utilise sans pénalisation.")
        return LinearRegression()
    if alpha is None or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("La pénalisation doit être positive.")
    if famille == "Ridge":
        return Ridge(alpha=alpha)
    if famille == "Lasso":
        return Lasso(alpha=alpha, max_iter=50_000, random_state=42)
    if part_l1 is None or not 0 < part_l1 <= 1:
        raise ValueError("Part L1 invalide.")
    return ElasticNet(alpha=alpha, l1_ratio=part_l1, max_iter=50_000, random_state=42)


def entrainer_lineaire(base, train, val, famille, alpha=None, part_l1=None):
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.exceptions import ConvergenceWarning

    variables, x, y, x_val = matrices_ml(base, train, val)
    estimateur = creer_modele(famille, alpha, part_l1)
    pipeline = make_pipeline(StandardScaler(), estimateur)
    debut = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            pipeline.fit(x, y)
        except ConvergenceWarning as exc:
            raise ValueError("L’algorithme n’a pas convergé. L’essai est écarté.") from exc
    previsions = valeurs(pipeline.predict(x_val))
    secondes = perf_counter() - debut
    poids = valeurs(estimateur.coef_)
    coefficients = {"intercept": float(estimateur.intercept_)}
    coefficients.update(zip(variables, poids))
    return dict(
        previsions=previsions,
        coefficients=coefficients,
        actifs=int(np.count_nonzero(poids)),
        n=len(y),
        temps=secondes,
        rang=int(np.linalg.matrix_rank(pipeline[0].transform(x))),
    )

"""Apprentissage sur Train. Les instantanés de validation restent disponibles en mémoire."""

import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .comparaison import ML, matrices_ml, valeurs

CODES = ("gradient_boosting", "xgboost")
TOLERANCE = 1e-8


def configuration(contenu, code):
    """Lire les hyperparamètres exacts des deux régressions dans le manifeste B02."""
    try:
        if code not in CODES:
            raise ValueError
        fiche = json.loads(contenu)["models"][code]
        params = fiche["hyperparameters"]
        entiers = {"n_estimators", "max_depth"}
        fractions = {"learning_rate", "subsample"}
        autres = set()
        if code == CODES[0]:
            entiers.add("min_samples_leaf")
        else:
            fractions.add("colsample_bytree")
            autres.update(["reg_lambda", "min_child_weight"])
        if not isinstance(params, dict) or set(params) != entiers | fractions | autres:
            raise ValueError
        for k in entiers:
            if type(params[k]) is not int or params[k] < 1:
                raise ValueError
        for k in fractions | autres:
            x = params[k]
            if (
                type(x) not in (int, float)
                or not isfinite(x)
                or x < 0
                or (k in fractions and not 0 < x <= 1)
            ):
                raise ValueError
        graine = fiche["seed"]
        if type(graine) is not int or not 0 <= graine < 2**31:
            raise ValueError
        return dict(params, random_state=graine)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Paramètres de boosting absents ou invalides dans le manifeste D05."
        ) from exc


# Empreinte du modèle original dont la copie native XGBoost a été extraite.
SOURCE_D05 = "b193bfe21fba627ee71f822d831e1cd9170cbba1c74c7a612f214ec0a83a4cb9"
NATIF = Path(__file__).parent / "references" / "xgboost_b02.ubj"


def _modele(code, parametres, gele, contenu):
    if gele:
        from xgboost import XGBRegressor

        if json.loads(contenu)["models"][code].get("sha256") != SOURCE_D05:
            raise ValueError(
                "Le manifeste désigne une autre version du modèle. Vérifie la référence D05."
            )
        modele = XGBRegressor(n_jobs=4)
        modele.load_model(str(NATIF))
        return modele
    # Les deux constructeurs du projet gardent les options fixes du D05.
    if code == "gradient_boosting":
        from src.models.gradient_boosting import build_model
    else:
        from src.models.xgboost_model import build_model
    params = parametres.copy()
    seed = params.pop("random_state")
    return build_model(params, seed=seed)


def _etapes(modele, code, x, n):
    """Ligne 0 = prévision initiale. La ligne k inclut exactement les k premiers arbres."""
    if code == "gradient_boosting":
        yield modele.init_.predict(x)
        yield from modele.staged_predict(x)
    else:
        from xgboost import DMatrix

        booster = modele.get_booster()
        conf = json.loads(booster.save_config())["learner"]["learner_model_param"]
        # La forme du base_score peut être scalaire ou une liste à un élément.
        depart = float(str(conf["base_score"]).strip("[]"))
        yield np.full(len(x), np.float32(depart), dtype=float)
        donnees = DMatrix(x, nthread=1)
        for k in range(1, n + 1):
            yield booster.predict(donnees, iteration_range=(0, k))


def _trajectoire(modele, code, x, n):
    serie = np.empty((n + 1, len(x)), dtype=float)
    for k, prev in enumerate(_etapes(modele, code, x, n)):
        serie[k] = prev
    if k != n or not np.allclose(serie[-1], modele.predict(x), atol=1e-10, rtol=0):
        raise ValueError("La dernière étape ne correspond pas au modèle complet.")
    return valeurs(serie)


def erreurs(serie, cibles):
    residus = serie - np.asarray(cibles, dtype=float)
    return np.mean(np.abs(residus), axis=1), np.sqrt(np.mean(residus**2, axis=1))


def entrainer_boosting(base, train, val, code, contenu, *, gele=False):
    p = configuration(contenu, code)
    noms, x, y, xv = matrices_ml(base, train, val)
    if len(y) != 1237:
        raise ValueError("Le D05 attend 1 237 lignes de Train.")
    if gele and code != "xgboost":
        raise ValueError("Cette référence est réservée à XGBoost.")
    x = pd.DataFrame(x, columns=noms, index=pd.DatetimeIndex(train.Date.sort_values(), name="Date"))
    xv = pd.DataFrame(xv, columns=noms, index=pd.DatetimeIndex(base.Date, name="Date"))
    cible = pd.Series(y, index=x.index, name="Target")
    debut = perf_counter()
    modele = _modele(code, p, gele, contenu)
    if not gele:
        debut = perf_counter()
        modele.fit(x, cible)
    elif (
        modele.get_booster().num_boosted_rounds() != p["n_estimators"]
        or modele.get_booster().feature_names != noms
    ):
        raise ValueError("Nombre d’arbres ou ordre des variables incompatible avec le modèle gelé.")
    temps = perf_counter() - debut
    n = p["n_estimators"]
    train_mae, train_rmse = erreurs(_trajectoire(modele, code, x, n), y)
    cumul = _trajectoire(modele, code, xv, n)
    val_mae, val_rmse = erreurs(cumul, base.Realise)
    courbe = pd.DataFrame(
        {
            "Arbres": np.arange(n + 1),
            "MAE_Train": train_mae,
            "MAE_Validation": val_mae,
            "RMSE_Train": train_rmse,
            "RMSE_Validation": val_rmse,
        }
    )
    imp = valeurs(modele.feature_importances_)
    table = (
        pd.DataFrame({"Variable": noms, "Importance": imp})
        .sort_values("Importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return dict(
        code=code,
        gele=gele,
        nom=ML[code] + (" · modèle gelé" if gele else " · essai local"),
        base=base.copy(),
        params=p,
        temps=temps,
        n=len(y),
        previsions=cumul[-1],
        cumul=cumul,
        courbe=courbe,
        importance=table,
    )


def progression(e, ligne):
    """Corrections réellement appliquées, taux d’apprentissage déjà inclus."""
    if not 0 <= ligne < len(e["base"]):
        raise ValueError("Séance absente de la validation.")
    ligne_base = e["base"].iloc[ligne]
    cumul = e["cumul"][:, ligne]
    return pd.DataFrame(
        {
            "Date": ligne_base.Date,
            "Target_Date": ligne_base.Target_Date,
            "Arbres": np.arange(len(cumul)),
            "Prevision": cumul,
            "Correction": np.r_[0.0, np.diff(cumul)],
            "Realise": ligne_base.Realise,
        }
    )

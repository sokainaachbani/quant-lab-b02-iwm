"""D07 · Réestimer les modèles D03 sur Train et prédire une séance à la fois."""

from time import perf_counter
import warnings

import numpy as np
import pandas as pd

from .comparaison import calendrier, valeurs

# Les premières options reprennent les ordres des exports du D03.
ORDRES = ((0, 0, 1), (1, 0, 0), (1, 0, 1), (2, 0, 1), (1, 0, 2))
SAISONS = ((1, 0, 1, 5), (1, 0, 0, 5), (0, 0, 1, 5))
FAMILLES = ("ARIMA", "SARIMA", "SARIMAX")


def configuration(famille, choix):
    if famille not in FAMILLES:
        raise ValueError("Famille économétrique inconnue.")
    if famille == "ARIMA" and choix in ORDRES:
        return choix, None
    if famille != "ARIMA" and choix in SAISONS:
        return (1, 0, 1), choix
    raise ValueError("Configuration absente de la grille D03.")


def donnees(train, validation, famille):
    t = train.sort_values("Date").reset_index(drop=True)
    v = validation.sort_values("Date").reset_index(drop=True)
    if (
        len(t) != 1257
        or not t.Date.is_unique
        or not t.Date.dt.year.between(2018, 2022).all()
        or t.Date.max() >= v.Date.min()
    ):
        raise ValueError("Train doit contenir les 1 257 séances uniques de 2018 à 2022.")
    base = calendrier(v)
    suite = pd.concat([t, v], ignore_index=True)
    prix = valeurs(suite.IWM_Close)
    y = valeurs(suite.IWM_Return)
    if (prix <= 0).any() or not np.allclose(y[1:], np.diff(np.log(prix)), atol=1e-8, rtol=0):
        raise ValueError("Les rendements IWM ne correspondent pas aux clôtures successives.")
    xt = xv = None
    if famille == "SARIMAX":
        # La ligne de la cible porte SPY de la séance précédente, déjà connu à la décision.
        lag = valeurs(suite.SPY_Return_lag1)
        spy = valeurs(suite.SPY_Return)
        if not np.allclose(lag[1:], spy[:-1], atol=1e-10, rtol=0):
            raise ValueError("SPY_Return_lag1 doit reproduire le rendement SPY de la veille.")
        xt, xv = lag[: len(t), None], lag[len(t) :, None]
    return base, y[: len(t)], y[len(t) :], xt, xv


def ajuster(y, x, ordre, saison):
    # Imports à la demande pour que le démarrage et les autres vues restent légers.
    if saison is None:
        from statsmodels.tsa.arima.model import ARIMA

        return ARIMA(y, order=ordre, trend="c").fit()
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    modele = SARIMAX(
        y,
        exog=x,
        order=ordre,
        seasonal_order=saison,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return modele.fit(disp=False)


def prevoir_un_pas(ajuste, observations, exogene=None):
    # La colonne t de forecasts est la prévision AVANT assimilation de l'observation t.
    # Un passage du filtre avec paramètres fixes évite de refaire 502 fois le même historique.
    filtre = ajuste.append(observations, exog=exogene, refit=False)
    return valeurs(filtre.filter_results.forecasts[0, -len(observations) :]).copy()


def entrainer(train, validation, famille, choix):
    ordre, saison = configuration(famille, choix)
    base, yt, yv, xt, xv = donnees(train, validation, famille)
    debut = perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        ajuste = ajuster(yt, xt, ordre, saison)
        if not ajuste.mle_retvals.get("converged", False):
            raise ValueError("L’optimiseur n’a pas convergé. Essaie un autre ordre du D03.")
        previsions = prevoir_un_pas(ajuste, yv, xv)
    # Le 3 janvier sert à mettre à jour le filtre. La première cible commune est le 4.
    if len(previsions) != len(base) + 1:
        raise ValueError("Nombre de prévisions incompatible avec les dates de validation.")
    etiquette = str(ordre).replace(" ", "")
    if saison:
        etiquette += " × " + str(saison).replace(" ", "")
    return dict(
        nom=f"{famille} · essai {etiquette}",
        famille=famille,
        base=base,
        previsions=previsions[1:],
        temps=perf_counter() - debut,
        n=len(yt),
        aic=float(ajuste.aic),
        bic=float(ajuste.bic),
        parametres=dict(zip(ajuste.param_names, valeurs(ajuste.params))),
        alertes=list(
            dict.fromkeys(
                str(m.message)
                for m in messages
                if not issubclass(m.category, (DeprecationWarning, FutureWarning))
            )
        ),
    )

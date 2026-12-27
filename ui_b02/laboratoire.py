"""Vue Modèles du D07. Les données sont lues depuis les fichiers locaux du projet."""

import numpy as np
import pandas as pd
from .atelier import afficher_labo
import streamlit as st
from .commun import (
    RACINE,
    MARCHE,
    RISQUE,
    lire,
    titre,
    fr,
)
from .comparaison import (
    RF,
    NOMS,
    calendrier,
    aligner,
    previsions_ml,
    references,
)

from .vue_boosting import experience_boosting
from .vue_mlp import experience_mlp
from .vue_lstm import experience_lstm
from .vue_gru import experience_gru
from .vue_arbres import experience_arbres
from .coefficients import tableau_coefficients
from .lineaires import (
    EXPLICATIONS,
    entrainer_lineaire,
    MANIFESTE,
    parametres_d05,
)
from .econometrie import ORDRES, SAISONS, entrainer

TRAIN_ECO = "data/processed/econometric_splits/train.csv"
TRAIN = "data/processed/ml_splits/train_features.csv"
VALIDATION = "data/processed/ml_splits/validation_features.csv"
BASELINES = "results/ml/baselines/baselines_validation_predictions.csv"


def charger():
    base = calendrier(lire(MARCHE))
    pred = aligner(base, lire(RISQUE), {"Prevision": RF})
    sources = {RF: RISQUE}
    infos = []

    def ajouter(nouvelles, origine):
        pred.update(nouvelles)
        sources.update(dict.fromkeys(nouvelles, origine))

    # Utiliser d'abord le fichier de référence exporté. Si absent, refaire les règles D05.
    if (RACINE / BASELINES).is_file():
        try:
            ajouter(aligner(base, lire(BASELINES), NOMS), BASELINES)
        except (ValueError, KeyError, OSError) as e:
            infos.append(f"Références enregistrées ignorées · {e}")
    if NOMS["Last_Return"] not in pred:
        try:
            train, val = lire(TRAIN), lire(VALIDATION)
            aligner(base, val, {"IWM_Return_Current": "r"})
            ajouter(
                references(train, val), "Calcul sur train_features.csv et validation_features.csv"
            )
        except (ValueError, KeyError, OSError) as e:
            infos.append(f"Références indisponibles · {e}")
    for code in ("arima", "sarima", "sarimax"):
        fichier = f"reports/econometrics/results/{code}_validation_forecasts.csv"
        if (RACINE / fichier).is_file():
            try:
                ajouter(
                    aligner(base, lire(fichier), {"Predicted_Return": code.upper()}, True), fichier
                )
            except (ValueError, KeyError, OSError) as e:
                infos.append(f"{code.upper()} ignoré · {e}")
    erreurs = []
    for fichier in (
        "reports/risk_ml/volatilite_validation.csv",
        "reports/risk_ml/var_es_validation.csv",
    ):
        if not (RACINE / fichier).is_file():
            continue
        try:
            autres = previsions_ml(base, lire(fichier), pred[RF])
            if autres:
                ajouter(autres, fichier)
                break
        except (ValueError, KeyError, OSError) as e:
            erreurs.append(f"{fichier} · {e}")
    else:
        infos.extend(erreurs or ["Aucun export de prévisions multi-modèles compatible détecté."])
    return base, pred, sources, infos


def experience(base, pred, sources, famille):
    with st.container():
        a, b, c = st.columns([1.05, 1.35, 1], vertical_alignment="bottom")
        a.markdown("Variables")
        a.markdown("**30 · IWM et SPY**")
        manuel = famille == "Ridge" and st.checkbox("Essayer un autre α", key="manuel_ridge")
        alpha, part = None, None
        erreur_config = None
        if manuel:
            if "alpha_b02" not in st.session_state:
                st.session_state["alpha_b02"] = 1000.0
            alpha = b.select_slider(
                "Pénalisation α", [0.1, 1.0, 10.0, 100.0, 1000.0], key="alpha_b02"
            )
            reglage = f"α = {alpha:g}".replace(".", ",")
        else:
            try:
                alpha, part = parametres_d05(
                    (RACINE / MANIFESTE).read_text(encoding="utf-8-sig"), famille
                )
                reglage = (
                    "Sans pénalisation" if alpha is None else f"α = {alpha:.10g}".replace(".", ",")
                )
                if part is not None:
                    reglage += f" · part L1 = {fr(100*part, 2)} %"
                b.markdown("Réglage D05")
                b.markdown(f"**{reglage}**")
            except (OSError, ValueError) as erreur:
                erreur_config = str(erreur)
                reglage = ""
                b.warning(f"Vérifie le fichier {MANIFESTE}. {erreur_config}")
        lancer = c.button(
            f"Entraîner {famille}",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=erreur_config is not None,
        )
        st.write(EXPLICATIONS[famille])
        if manuel:
            st.caption(
                "Essai manuel · Le curseur utilise la grille historique du projet. Décoche la case pour reprendre le réglage D05."
            )
        elif famille != "OLS":
            st.caption(
                "Optuna a choisi les réglages sur cinq découpages chronologiques de Train. L’essai reprend les valeurs complètes du D05 sans relancer la recherche."
            )
        st.caption("Standardisation et ajustement sur Train uniquement.")
        stock = st.session_state.setdefault("essais_lineaires", {})
        if lancer:
            try:
                with st.spinner(f"Entraînement de {famille} sur Train…"):
                    e = entrainer_lineaire(
                        base, lire(TRAIN), lire(VALIDATION), famille, alpha=alpha, part_l1=part
                    )
                    e["nom"] = f"{famille} · essai" + (f" {reglage}" if manuel else " D05")
                    e["reglage"] = reglage
                    e["parametres"] = (manuel, alpha, part)
                    e["base"] = base.copy()
                    stock[famille] = e
                    selectionner(e["nom"], famille if famille in pred else NOMS["Historical_Mean"])
            except (
                ImportError,
                OSError,
                KeyError,
                ValueError,
                ArithmeticError,
                np.linalg.LinAlgError,
            ) as erreur:
                st.error(f"Essai non ajouté · {erreur}")
        for code, e in list(stock.items()):
            if not e["base"].equals(base):
                del stock[code]
                continue
            pred[e["nom"]] = e["previsions"]
            sources[e["nom"]] = f"Essai sur {TRAIN} et {VALIDATION}"
        if famille not in stock:
            return
        e = stock[famille]
        st.success(
            f"{e['nom']} · {e['n']} observations Train · {fr(e['temps'],3)} s · Coefficients non nuls · {e['actifs']} / 30"
        )
        if e["parametres"] != (manuel, alpha, part):
            st.info(
                f"Le dernier essai utilise {e['reglage']}. Clique sur Entraîner {famille} pour appliquer le changement."
            )
        if not e["actifs"]:
            st.info(
                "Tous les coefficients des variables valent zéro. La prévision se réduit à la moyenne des cibles de Train."
            )
        if famille in pred:
            ecart = np.max(np.abs(e["previsions"] - pred[famille]))
            ecart_lisible = "0" if ecart == 0 else f"{ecart:.4g}".replace(".", ",")
            st.caption(
                f"Écart absolu maximal avec {famille} enregistré sur les {len(base)} dates · {ecart_lisible} en rendement décimal."
            )
            if 0 < ecart <= 1e-8:
                st.caption("Les prévisions coïncident à 0,00000001 près.")
            if not e["parametres"][0] and ecart > 1e-8:
                st.warning(
                    "L’essai diffère de la série D05. Vérifie les données et les réglages du projet."
                )
        if st.checkbox("Afficher les coefficients", key=f"coeff_{famille}"):
            st.caption(
                "Chaque coefficient indique la variation du rendement prévu pour une hausse d’un écart-type de la variable, si les autres restent fixes. L’intercept donne le niveau de base."
            )
            if e["rang"] < 30:
                st.info(
                    f"Certaines variables se déduisent des autres (rang {e['rang']} sur 30). Par exemple, le momentum à 5 séances est égal à 5 fois la moyenne des rendements sur ces mêmes séances. Ces coefficients sont à interpréter ensemble."
                )
            coefs = e["coefficients"]
            if e["actifs"] < 30 and st.checkbox(
                "Masquer les coefficients nuls", key=f"non_nuls_{famille}"
            ):
                coefs = {k: v for k, v in coefs.items() if k == "intercept" or v != 0}
            tableau_coeff = {"intercept": coefs["intercept"]}
            tableau_coeff.update(
                sorted(
                    ((k, v) for k, v in coefs.items() if k != "intercept"),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )
            )
            st.html(tableau_coefficients(famille, tableau_coeff))
        if st.button(f"Retirer l’essai {famille}", key=f"retirer_{famille}"):
            del stock[famille]
            st.rerun()


def selectionner(nom, reference):
    # Le benchmark reprend le dernier calcul à son ouverture.
    st.session_state["choix_b02"] = (nom, reference)


def experience_eco(base, pred, sources, famille):
    with st.container():
        a, b, c = st.columns([1.1, 1.3, 1], vertical_alignment="bottom")
        a.markdown("Données d’entraînement")
        a.markdown("**IWM et SPY**" if famille == "SARIMAX" else "**IWM**")
        simple = famille == "ARIMA"
        choix = b.selectbox(
            "Ordre (p, d, q)" if simple else "Saison (P, D, Q, s)",
            ORDRES if simple else SAISONS,
            format_func=lambda x: str(x),
            key=f"ordre_{famille}",
        )
        lancer = c.button(
            f"Entraîner {famille}", icon=":material/play_arrow:", type="primary", width="stretch"
        )
        textes = {
            "ARIMA": "Selon l’ordre choisi, le modèle utilise les rendements passés d’IWM ou les erreurs de prévision, ou les deux.",
            "SARIMA": "Ordre (1, 0, 1) et saisonnalité de cinq séances pour les rendements d’IWM.",
            "SARIMAX": "SARIMA (1, 0, 1) avec saison de cinq séances et rendement de SPY connu à la clôture précédente.",
        }
        st.caption(
            textes[famille]
            + " Ajustement sur Train uniquement. Les paramètres restent fixes pendant la validation."
        )
        stock = st.session_state.setdefault("experiences_eco", {})
        if lancer:
            try:
                with st.spinner(f"Ajustement de {famille} sur Train et prévisions à un pas…"):
                    essai = entrainer(lire(TRAIN_ECO), lire(MARCHE), famille, choix)
                    if not essai["base"].equals(base):
                        raise ValueError(
                            "Les dates ou les réalisations ne correspondent pas au laboratoire."
                        )
                    essai["choix_ordre"] = choix
                    stock[famille] = essai
                    selectionner(essai["nom"], famille if famille in pred else RF)
            except (
                ImportError,
                OSError,
                KeyError,
                ValueError,
                RuntimeError,
                ArithmeticError,
                np.linalg.LinAlgError,
            ) as erreur:
                st.error(f"Essai non ajouté · {erreur}")
        for code, essai in list(stock.items()):
            if not essai["base"].equals(base):
                del stock[code]
                continue
            nom = essai["nom"]
            pred[nom] = essai["previsions"]
            sources[nom] = f"Essai en mémoire · {TRAIN_ECO} et validation.csv"
        if famille in stock:
            e = stock[famille]
            st.success(
                f"{e['nom']} · Convergence obtenue · {e['n']} observations Train · {fr(e['temps'],3)} s"
            )
            if choix != (ORDRES[0] if simple else SAISONS[0]):
                st.caption(
                    "Le premier ordre du menu reproduit la configuration de référence du D03."
                )
            if famille in pred:
                ecart = np.max(np.abs(e["previsions"] - pred[famille]))
                st.write(
                    f"Écart absolu maximal avec {famille} enregistré sur les 501 dates · {ecart:.3g} en rendement décimal"
                )
            st.caption(
                f"AIC Train {fr(e['aic'])} · BIC Train {fr(e['bic'])} · Dernier essai conservé par famille. Changer l’ordre ne relance aucun calcul."
            )
            for msg in e["alertes"]:
                st.warning(msg)
            if st.checkbox("Afficher les coefficients", key=f"coeff_{famille}"):
                st.html(tableau_coefficients(famille, e["parametres"]))
                st.caption(
                    "L1 désigne la séance avant la date prévue. Une erreur de prévision est le rendement observé moins le rendement prévu. Le signe d’un coefficient ne suffit pas à établir une relation de cause à effet."
                )
            if st.button(f"Retirer l’essai {famille}"):
                del stock[famille]
                st.rerun()


def afficher():
    titre(
        "02",
        "Modèles",
        "IWM · Rendement logarithmique de la prochaine séance · Validation 2023–2024",
    )
    base, pred, sources, infos = charger()

    def lancer(groupe, modele):
        if groupe == "Régressions":
            return experience(base, pred, sources, modele)
        if groupe == "Séries temporelles":
            return experience_eco(base, pred, sources, modele)
        args = (base, pred, sources, selectionner, TRAIN, VALIDATION)
        if groupe == "Arbres":
            return experience_arbres(*args, modele=modele)
        if groupe == "Boosting":
            return experience_boosting(*args, modele=modele)
        return {"MLP": experience_mlp, "LSTM": experience_lstm, "GRU": experience_gru}[modele](
            *args
        )

    afficher_labo(base, pred, sources, infos, lancer)

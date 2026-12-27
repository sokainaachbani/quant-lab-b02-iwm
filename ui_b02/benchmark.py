"""Comparaison des prévisions alignées du laboratoire. Fonctions sans interface ni accès disque."""

import numpy as np
import pandas as pd
from .comparaison import NOMS, scores, valeurs

FAMILLES = {
    "Régressions": ("OLS", "Ridge", "Lasso", "Elastic Net"),
    "Séries temporelles": ("ARIMA", "SARIMA", "SARIMAX"),
    "Arbres": ("Arbre de décision", "Random Forest"),
    "Boosting": ("Gradient Boosting", "XGBoost"),
    "Réseaux de neurones": ("MLP", "LSTM", "GRU"),
}
CLASSES = ("Hausse", "Baisse", "Nul")
EQUILIBRE = "Score équilibré (%)"
HAUSSES = "Hausses détectées (%)"
BAISSES = "Baisses détectées (%)"
DIRECTION = "Direction (%)"
TRIS = ("MAE", "RMSE", DIRECTION, EQUILIBRE, HAUSSES, BAISSES)


def famille(nom):
    racine = nom.split(" · ")[0]
    if racine in NOMS.values():
        return "Baselines"
    return next((k for k, v in FAMILLES.items() if racine in v), "Autres")


def signes(y):
    y = valeurs(y)
    if y.ndim != 1 or not len(y):
        raise ValueError("Une série non vide à une dimension est attendue.")
    return np.where(y > 0, 0, np.where(y < 0, 1, 2))


def confusion(y, p):
    """Lignes observées, colonnes prévues. Le zéro garde une classe distincte."""
    a, b = signes(y), signes(p)
    if a.shape != b.shape:
        raise ValueError("Séries de longueurs différentes.")
    return np.bincount(3 * a + b, minlength=9).reshape(3, 3)


def indicateurs(y, p):
    m = confusion(y, p)
    taux = [100 * m[i, i] / m[i].sum() if m[i].sum() else np.nan for i in range(2)]
    err = valeurs(y) - valeurs(p)
    return {
        EQUILIBRE: sum(taux) / 2,
        HAUSSES: taux[0],
        BAISSES: taux[1],
        "Hausses prévues": m[:, 0].sum(),
        "Baisses prévues": m[:, 1].sum(),
        "Prévisions nulles": m[:, 2].sum(),
        "Hausses trouvées": m[0, 0],
        "Baisses trouvées": m[1, 1],
        "Résidu moyen": err.mean(),
        "Erreur absolue max.": np.abs(err).max(),
    }


def tableau(base, pred, essais=()):
    if not pred:
        raise ValueError("Aucune prévision disponible.")
    mesures = scores(base.Realise, pred)
    autres = pd.DataFrame.from_dict(
        {n: indicateurs(base.Realise, p) for n, p in pred.items()}, orient="index"
    )
    t = mesures.join(autres)
    t.index.name = "Modèle"
    t["Famille"] = [famille(n) for n in t.index]
    t["Origine"] = [
        "Rejeu" if n in essais and "gelé" in n else "Essai" if n in essais else "Référence"
        for n in t.index
    ]
    return t


def classer(t, critere, portee="Références", groupe="Toutes"):
    if critere not in TRIS:
        raise ValueError("Critère non reconnu.")
    if portee == "Références":
        t = t.loc[t.Origine == "Référence"]
    elif portee == "Mes essais":
        t = t.loc[t.Origine != "Référence"]
    if groupe != "Toutes":
        t = t.loc[t.Famille == groupe]
    t = t.copy()
    bas = critere in ("MAE", "RMSE")
    t.insert(0, "Rang", t[critere].rank(method="min", ascending=bas).astype("Int64"))
    return t.sort_values(critere, ascending=bas, kind="stable")


def journal(base, pred, nom, ref=None):
    df = base[["Date", "Target_Date", "Realise"]].copy().reset_index(drop=True)
    df["Modele"] = nom
    df["Prevision"] = valeurs(pred[nom])
    df["Residu"] = df.Realise - df.Prevision
    df["Erreur_absolue"] = df.Residu.abs()
    obs, prev = signes(df.Realise), signes(df.Prevision)
    df["Sens_observe"] = np.take(CLASSES, obs)
    df["Sens_prevu"] = np.take(CLASSES, prev)
    df["Correct"] = obs == prev
    if ref:
        df["Comparateur"] = ref
        df["Prevision_comparateur"] = valeurs(pred[ref])
        df["Residu_comparateur"] = df.Realise - df.Prevision_comparateur
        ref_signes = signes(df.Prevision_comparateur)
        df["Correct_comparateur"] = obs == ref_signes
        df["Desaccord"] = prev != ref_signes
    return df


def filtrer(df, choix, annee="Toutes"):
    t = df if annee == "Toutes" else df.loc[df.Target_Date.dt.year == int(annee)]
    if choix == "Erreurs de sens":
        return t.loc[~t.Correct]
    if choix == "Désaccords":
        return t.loc[t.Desaccord]
    if choix == "Hausses manquées":
        return t.loc[(t.Realise > 0) & ~t.Correct]
    if choix == "Baisses manquées":
        return t.loc[(t.Realise < 0) & ~t.Correct]
    if choix == "Toutes":
        return t
    raise ValueError("Filtre non reconnu.")


def en_memoire(etat, base):
    """Réunir les essais des sept panneaux, même quand les widgets sont masqués."""
    registre = {}
    for groupe in (
        "essais_lineaires",
        "experiences_eco",
        "essais_arbres",
        "essais_boost",
        "mlp_essais",
    ):
        stock = etat.get(groupe, {})
        for k, e in list(stock.items()):
            if e["base"].equals(base):
                registre[e["nom"]] = e
            else:
                del stock[k]
    for nom in ("LSTM", "GRU"):
        cle = "essai_" + nom.lower()
        e = etat.get(cle)
        if e is not None:
            if e["base"].equals(base):
                registre[nom + " · essai local"] = e
            else:
                del etat[cle]
    return registre

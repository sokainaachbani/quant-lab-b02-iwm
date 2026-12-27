"""Comparaisons à horizon d'une séance. Les calculs restent indépendants de Streamlit."""

import numpy as np
import pandas as pd

RF = "Random Forest"
NOMS = {
    "Zero_Return": "Rendement nul",
    "Historical_Mean": "Moyenne historique",
    "Last_Return": "Dernier rendement",
    "Rolling_Mean_5": "Moyenne mobile 5",
    "Rolling_Mean_20": "Moyenne mobile 20",
}
ML = {
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elastic_net": "Elastic Net",
    "decision_tree": "Arbre de décision",
    "random_forest": RF,
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
}


def valeurs(x):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Une valeur numérique manque ou est infinie.")
    return a


def calendrier(prix):
    p = prix.sort_values("Date").reset_index(drop=True)
    if (
        len(p) != 502
        or not p.Date.is_unique
        or p.Date.isna().any()
        or not p.Date.dt.year.isin([2023, 2024]).all()
    ):
        raise ValueError("La validation B02 doit contenir 502 séances uniques de 2023 et 2024.")
    cours = valeurs(p.IWM_Close)
    if (cours <= 0).any():
        raise ValueError("Clôture IWM invalide.")
    return pd.DataFrame(
        {
            "Date": p.Date.iloc[:-1].to_numpy(),
            "Target_Date": p.Date.iloc[1:].to_numpy(),
            "Realise": np.log(cours[1:] / cours[:-1]),
        }
    )


def aligner(base, table, colonnes, econometrie=False):
    """Pour D03, Date désigne la réalisation. Dans D05, elle désigne la décision."""
    t = table.copy()
    if econometrie:
        t = t.rename(columns={"Date": "Target_Date"})
        # Une prévision du 3 janvier n'a pas de décision antérieure dans Validation.
        t = t[t.Target_Date != base.Date.iloc[0]]
    if (
        len(t) != len(base)
        or not t.Target_Date.is_unique
        or set(t.Target_Date) != set(base.Target_Date)
    ):
        raise ValueError("Dates cibles incomplètes, dupliquées ou hors période.")
    t = t.set_index("Target_Date").loc[base.Target_Date].reset_index()
    if not econometrie and not (t.Date.to_numpy() == base.Date.to_numpy()).all():
        raise ValueError("La décision doit précéder la cible d’une séance.")
    for nom in ("Actual_Return", "Target", "Reel"):
        if nom in t and not np.allclose(valeurs(t[nom]), base.Realise, rtol=0, atol=1e-8):
            raise ValueError("Les rendements réalisés diffèrent de ceux du fichier gelé.")
    return {libelle: valeurs(t[col]) for col, libelle in colonnes.items()}


def references(train, validation):
    """Reproduction des cinq règles de src/models/baselines.py sur les lignes ML du D05."""
    t = train.sort_values("Date")
    v = validation.sort_values("Date")
    if (
        len(t) < 20
        or not t.Date.is_unique
        or t.Date.isna().any()
        or not t.Date.dt.year.between(2018, 2022).all()
        or t.Date.max() >= v.Date.min()
    ):
        raise ValueError("Les dates des caractéristiques Train sont invalides.")
    # D05 distingue la cible à prévoir (t+1) du rendement observé à la décision (t).
    # Toutes les cibles utilisées pour cette moyenne sont connues avant Validation.
    if not {"Target", "Target_Date"}.issubset(t.columns):
        raise ValueError("Train doit contenir Target et Target_Date.")
    if (
        not t.Target_Date.is_unique
        or not (t.Date < t.Target_Date).all()
        or not t.Target_Date.dt.year.between(2018, 2022).all()
        or t.Target_Date.max() >= v.Date.min()
    ):
        raise ValueError("Les dates cibles de Train doivent précéder la validation.")
    moyenne_cible = valeurs(t.Target).mean()
    # Le D05 utilise toujours les rendements courants pour les moyennes mobiles.
    historique = valeurs(t.IWM_Return_Current)
    courant = valeurs(v.IWM_Return_Current)
    serie = pd.Series(np.r_[historique, courant])
    pred = {
        NOMS["Zero_Return"]: np.zeros(len(v)),
        NOMS["Historical_Mean"]: np.full(len(v), moyenne_cible),
        NOMS["Last_Return"]: courant,
    }
    for n in (5, 20):
        pred[NOMS[f"Rolling_Mean_{n}"]] = serie.rolling(n).mean().tail(len(v)).to_numpy()
    return pred


def previsions_ml(base, table, rf):
    """Garder une seule prévision de moyenne par modèle, indépendamment du risque."""
    t = table.copy()
    if not {"Modele", "Prevision", "Date", "Target_Date"}.issubset(t):
        raise ValueError("Champs attendus · Modele, Prevision, Date et Target_Date.")
    t["Modele"] = t.Modele.astype(str).str.lower().str.strip()
    if "Risque" in t:
        t = t[t.Risque.astype(str).str.upper().str.replace(" ", "", regex=False) == "GARCH(1,1)"]
    res = {}
    for code, groupe in t.groupby("Modele"):
        if code in ML:
            res.update(aligner(base, groupe, {"Prevision": ML[code]}))
    if RF not in res or not np.allclose(res[RF], rf, rtol=0, atol=1e-8):
        raise ValueError("La série Random Forest ne correspond pas au D06.")
    del res[RF]
    return res


def scores(y, predictions):
    y = valeurs(y)
    lignes = []
    for nom, prevision in predictions.items():
        p = valeurs(prevision)
        if p.shape != y.shape:
            raise ValueError("Séries de longueurs différentes.")
        residu = y - p
        ok = int(np.sum(np.sign(y) == np.sign(p)))
        lignes.append(
            {
                "Modèle": nom,
                "MAE": np.mean(abs(residu)),
                "RMSE": np.sqrt(np.mean(residu**2)),
                "Direction (%)": 100 * ok / len(y),
                "Sens correct": ok,
                "Séances": len(y),
            }
        )
    return pd.DataFrame(lignes).set_index("Modèle")


def matrices_ml(base, train, val):
    """Construire les entrées dans un ordre fixe en excluant les cibles des variables."""
    variables = [f"{a}_Return_Current" for a in ("IWM", "SPY")]
    variables += [f"{a}_Lag_{n}" for n in (1, 2, 3, 5, 10) for a in ("IWM", "SPY")]
    variables += [
        f"{a}_{m}_{n}"
        for n in (5, 10, 20)
        for m in ("MA", "Vol", "Momentum")
        for a in ("IWM", "SPY")
    ]
    t = train.sort_values("Date")
    v = val.sort_values("Date")
    if (
        t.empty
        or not t.Date.is_unique
        or not t.Target_Date.is_unique
        or not (t.Date < t.Target_Date).all()
        or not t.Date.dt.year.between(2018, 2022).all()
        or not t.Target_Date.dt.year.between(2018, 2022).all()
        or t.Target_Date.max() >= base.Date.min()
    ):
        raise ValueError("Séparation Train et Validation invalide.")
    aligner(base, v, {"IWM_Return_Current": "r"})
    if not (t.Target_Date.to_numpy()[:-1] == t.Date.to_numpy()[1:]).all():
        raise ValueError("Train contient une rupture entre dates de décision et dates cibles.")
    if not np.allclose(
        valeurs(t.Target)[:-1], valeurs(t.IWM_Return_Current)[1:], atol=1e-8, rtol=0
    ):
        raise ValueError("Les cibles Train ne correspondent pas aux rendements suivants.")
    if not np.array_equal(v.Target_Date.to_numpy(), base.Target_Date.to_numpy()):
        raise ValueError("Les dates de validation doivent être dans l’ordre des cibles.")
    if not np.allclose(
        valeurs(v.IWM_Return_Current)[1:], valeurs(base.Realise)[:-1], atol=1e-8, rtol=0
    ):
        raise ValueError("Les rendements de validation sont décalés.")
    return variables, valeurs(t[variables]), valeurs(t.Target), valeurs(v[variables])


def entrainer_ridge(base, train, val, alpha, *, avec_coefficients=False):
    """Conserver l'interface de l'essai Ridge disponible depuis l’étape 5.1."""
    from .lineaires import entrainer_lineaire

    essai = entrainer_lineaire(base, train, val, "Ridge", alpha=alpha)
    if avec_coefficients:
        return essai["previsions"], essai["coefficients"]
    return essai["previsions"]

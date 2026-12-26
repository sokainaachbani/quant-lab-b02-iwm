import numpy as np
import pandas as pd

from scipy.stats import t
from src.ml_common import ROOT


# ============================================================
# 1. CALCUL VAR ET EXPECTED SHORTFALL
# ============================================================

def calculer_risque(mu, sigma, nu, niveau):

    # Probabilité de dépassement
    alpha = 1 - niveau / 100

    # Quantile de la distribution de Student
    q = t.ppf(alpha, df=nu)

    # Standardisation de la distribution
    scale = np.sqrt((nu - 2) / nu)

    # Value at Risk
    var = -mu - sigma * scale * q

    # Expected Shortfall
    facteur = (nu + q**2) / (nu - 1)

    es = (
        -mu
        + sigma * scale * facteur
        * t.pdf(q, df=nu) / alpha
    )

    return var, es

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def main():

    dossier = ROOT / "reports/risk_ml"

    df = pd.read_csv(
        dossier / "volatilite_validation.csv"
    )

    params = pd.read_csv(
        dossier / "parametres_train.csv"
    )

    # Association des degrés de liberté à chaque modèle
    cles = ["Modele", "Risque"]

    df = df.merge(
        params[cles + ["Nu"]],
        on=cles,
        how="left",
        validate="many_to_one"
    )

    # Extraction des paramètres
    mu = df["Prevision"].to_numpy()
    sigma = df["Sigma"].to_numpy()
    nu = df["Nu"].to_numpy()

    # Vérification des données
    if (
        not np.isfinite([mu, sigma, nu]).all()
        or (sigma <= 0).any()
        or (nu <= 2).any()
    ):
        raise ValueError(
            "Prévisions, volatilités ou paramètres Student invalides."
        )

    # ========================================================
    # 3. CALCUL AUX DEUX NIVEAUX DE CONFIANCE
    # ========================================================

    for niveau in (95, 99):

        var, es = calculer_risque(
            mu, sigma, nu, niveau
        )

        # Vérification de la cohérence
        if (
            not np.isfinite([var, es]).all()
            or (es < var).any()
        ):
            raise ValueError(
                f"VaR ou ES incohérente à {niveau} %"
            )

        df[f"VaR_{niveau}"] = var
        df[f"ES_{niveau}"] = es

    # Vérification des niveaux de risque
    if (
        (df["VaR_99"] < df["VaR_95"]).any()
        or (df["ES_99"] < df["ES_95"]).any()
    ):
        raise ValueError(
            "Vérifie les niveaux de risque."
        )

    # ========================================================
    # 4. SAUVEGARDE DES RESULTATS
    # ========================================================

    df.to_csv(
        dossier / "var_es_validation.csv",
        index=False
    )

    print("Dimensions :", df.shape)

    # Exemple Random Forest + GARCH
    rf = df[
        (df.Modele == "random_forest")
        & (df.Risque == "GARCH(1,1)")
    ]

    cols = [
        "Date",
        "Target_Date",
        "VaR_95",
        "ES_95",
        "VaR_99",
        "ES_99"
    ]

    print(
        rf[cols].head(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()
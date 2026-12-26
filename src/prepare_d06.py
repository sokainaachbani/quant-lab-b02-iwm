import numpy as np
import pandas as pd

from src.ml_common import ROOT, load_xy


def main():

    # ========================================================
    # 1. CHARGEMENT DES PREVISIONS
    # ========================================================

    cles = ["Date", "Target_Date"]

    mesures = [
        "Prevision",
        "Sigma",
        "VaR_95",
        "ES_95",
        "VaR_99",
        "ES_99"
    ]

    df = pd.read_csv(
        ROOT / "reports/risk_ml/var_es_validation.csv",
        parse_dates=cles
    )

    # ========================================================
    # 2. SELECTION RANDOM FOREST + GARCH
    # ========================================================

    masque = (
        (df["Modele"] == "random_forest")
        & (df["Risque"] == "GARCH(1,1)")
    )

    rf = (
        df.loc[masque, cles + mesures]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # ========================================================
    # 3. VERIFICATION DES DATES
    # ========================================================

    train, _, _ = load_xy("train")
    val, _, dates = load_xy("validation")

    pd.testing.assert_frame_equal(
        rf[cles],
        dates
    )

    prix = pd.read_csv(
        ROOT / "data/processed/econometric_splits/validation.csv",
        usecols=["Date", "IWM_Open", "IWM_Close"],
        parse_dates=["Date"]
    ).sort_values("Date")

    if not (
        np.array_equal(
            rf["Date"], prix["Date"].iloc[:-1]
        )
        and np.array_equal(
            rf["Target_Date"], prix["Date"].iloc[1:]
        )
    ):
        raise ValueError(
            "Les dates ne correspondent pas aux séances consécutives."
        )

    # ========================================================
    # 4. REGIMES DE VOLATILITE B02
    # ========================================================

    # Seuil calculé uniquement sur Train
    seuil = train["IWM_Vol_20"].median()

    rf["IWM_Vol_20"] = val["IWM_Vol_20"].to_numpy()

    if (
        not np.isfinite(seuil)
        or not np.isfinite(rf.iloc[:, 2:].to_numpy()).all()
    ):
        raise ValueError("Valeur manquante ou infinie.")

    rf["Regime"] = np.where(
        rf["IWM_Vol_20"] > seuil,
        "High",
        "Low"
    )

    # ========================================================
    # 5. EXPORT DES DONNEES POUR D06
    # ========================================================

    sortie = (
        ROOT / "reports/risk_ml/B02_RF_GARCH_validation.csv"
    )

    rf.to_csv(sortie, index=False)

    print("Dimensions :", rf.shape)
    print(f"Seuil Train : {seuil:.4%}")

    print(rf["Regime"].value_counts())

    print("Fichier créé :", sortie)


if __name__ == "__main__":
    main()
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# D06 - Preparation des donnees du backtest
# B02 - IWM
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RISK_PATH = (
    ROOT / "reports" / "risk_ml"
    / "B02_RF_GARCH_validation.csv"
)

PRICE_PATH = (
    ROOT / "data" / "processed"
    / "econometric_splits" / "validation.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "backtest"


def prepare_backtest_data():

    # 1. Chargement des donnees
    df_risk = pd.read_csv(
        RISK_PATH,
        parse_dates=["Date", "Target_Date"]
    )

    df_prices = pd.read_csv(
        PRICE_PATH,
        parse_dates=["Date"],
        usecols=["Date", "IWM_Open", "IWM_Close"]
    )

    # 2. Tri chronologique
    df_risk = df_risk.sort_values(
        "Date"
    ).reset_index(drop=True)

    df_prices = df_prices.sort_values(
        "Date"
    ).reset_index(drop=True)

    # 3. Prix de cloture disponibles a la date t
    prices_t = df_prices[
        ["Date", "IWM_Close"]
    ].rename(
        columns={"IWM_Close": "Close_t"}
    )

    # 4. Prix de la seance suivante t+1
    prices_t1 = df_prices.rename(
        columns={
            "Date": "Target_Date",
            "IWM_Open": "Open_t1",
            "IWM_Close": "Close_t1"
        }
    )

    # 5. Fusion avec le prix de cloture a t
    df = df_risk.merge(
        prices_t,
        on="Date",
        how="left",
        validate="one_to_one"
    )

    # 6. Fusion avec les prix d'execution a t+1
    df = df.merge(
        prices_t1,
        on="Target_Date",
        how="left",
        validate="one_to_one"
    )

    # 7. Conversion du signal logarithmique
    # vers une echelle de rendement simple
    df["Prevision_simple"] = np.expm1(
        df["Prevision"]
    )

    # 8. Rendement realise pendant la nuit
    df["Return_overnight"] = (
        df["Open_t1"] / df["Close_t"] - 1
    )

    # 9. Rendement realise entre ouverture et cloture
    df["Return_intraday"] = (
        df["Close_t1"] / df["Open_t1"] - 1
    )

    # 10. Rendement realise de cloture a cloture
    df["Return_close_to_close"] = (
        df["Close_t1"] / df["Close_t"] - 1
    )

    # 11. Controles de coherence
    if len(df) != 501:
        raise ValueError("Nombre de lignes incorrect.")

    if df.isna().any().any():
        raise ValueError("Valeurs manquantes detectees.")

    if not np.isfinite(
        df.select_dtypes(include="number")
    ).all().all():
        raise ValueError("Valeurs numeriques invalides.")

    if not (df["Target_Date"] > df["Date"]).all():
        raise ValueError("Erreur de calendrier.")

    if not df["Date"].equals(
        df_prices["Date"].iloc[:-1].reset_index(drop=True)
    ):
        raise ValueError("Dates de decision incorrectes.")

    if not df["Target_Date"].equals(
        df_prices["Date"].iloc[1:].reset_index(drop=True)
    ):
        raise ValueError("Dates d'execution incorrectes.")

    if (df[["Close_t", "Open_t1", "Close_t1", "Sigma"]] <= 0).any().any():
        raise ValueError("Prix ou volatilite invalide.")

    # Verification de la decomposition des rendements
    if not np.allclose(
        (1 + df["Return_overnight"])
        * (1 + df["Return_intraday"]),
        1 + df["Return_close_to_close"]
    ):
        raise ValueError("Erreur de calcul des rendements.")

    return df


if __name__ == "__main__":

    df_backtest = prepare_backtest_data()

    print("=" * 60)
    print("D06 - PREPARATION DES DONNEES")
    print("=" * 60)

    print("\nDimensions :", df_backtest.shape)

    print("\nApercu des donnees :")

    columns = [
        "Date",
        "Target_Date",
        "Prevision",
        "Prevision_simple",
        "Sigma",
        "Regime",
        "Close_t",
        "Open_t1",
        "Close_t1"
    ]

    print(
        df_backtest[columns]
        .head()
        .to_string(index=False)
    )

    print("\nStatistiques des rendements :")

    print(
        df_backtest[
            [
                "Prevision_simple",
                "Return_overnight",
                "Return_intraday",
                "Return_close_to_close"
            ]
        ].describe().round(6)
    )

    print("\nRepartition des regimes :")
    print(df_backtest["Regime"].value_counts())

    print(
        "\nValeurs manquantes :",
        df_backtest.isna().sum().sum()
    )

    # Sauvegarde
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "backtest_validation.csv"

    df_backtest.to_csv(output_path, index=False)

    print("\nTous les controles sont valides.")
    print("Fichier sauvegarde :", output_path)
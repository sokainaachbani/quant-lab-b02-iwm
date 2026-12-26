import numpy as np
import pandas as pd
import pytest

from src.backtest import INPUT, run_backtest

from src.benchmarks import (
    buy_and_hold_strategy,
    cash_strategy
)

from src.prepare_backtest import PRICE_PATH

from src.strategy import generate_signal


# ============================================================
# D06 - Tests automatiques du moteur de backtesting
# B02 - IWM
# ============================================================


# ============================================================
# 1. Creation de donnees fictives controlees
# ============================================================

@pytest.fixture
def sample():

    """
    Deux decisions et deux executions fictives.

    Premiere decision : achat
    Deuxieme decision : vente totale

    Passage du vendredi au lundi.
    """

    return pd.DataFrame({

        "Date": pd.to_datetime([
            "2023-01-06",
            "2023-01-09"
        ]),

        "Target_Date": pd.to_datetime([
            "2023-01-09",
            "2023-01-10"
        ]),

        "Prevision_simple": [
            0.003,
            -0.001
        ],

        "Sigma": [
            0.005,
            0.005
        ],

        "Regime": [
            "Low",
            "High"
        ],

        "Close_t": [
            80.0,
            102.0
        ],

        "Open_t1": [
            100.0,
            105.0
        ],

        "Close_t1": [
            102.0,
            90.0
        ]
    })


# ============================================================
# TESTS 1 et 2 - Frais, glissement et capital
# ============================================================

@pytest.mark.parametrize(
    "mult,q",
    [
        (1, 999),
        (2, 998)
    ]
)
def test_costs_and_capital(sample, mult, q):

    j = run_backtest(
        sample,
        cost_multiplier=mult
    )

    # Verification des quantites achetees et vendues
    assert j["Quantity"].tolist() == [q, -q]

    # Verification des positions restantes
    assert j["Shares"].tolist() == [q, 0]

    # Calcul theorique des frais
    expected = (
        np.array([100.0, 105.0])
        * q
        * 0.0005
        * mult
    )

    # Verification des frais
    np.testing.assert_allclose(
        j["Fees"],
        expected
    )

    # Verification du glissement
    np.testing.assert_allclose(
        j["Slippage"],
        expected
    )

    # Calcul theorique du capital final
    final = (
        100000
        + q * (105 - 100)
        - 2 * expected.sum()
    )

    # Verification du capital final
    assert j["Equity"].iloc[-1] == pytest.approx(
        final,
        abs=1e-6
    )


# ============================================================
# TEST 3 - Calendrier et execution a l'ouverture t+1
# ============================================================

def test_timing(sample):

    j = run_backtest(sample)

    # Verification des transactions
    assert j["Trade"].tolist() == [
        "BUY",
        "SELL"
    ]

    # Achat au prix d'ouverture de 100 USD
    assert j["Notional"].iloc[0] == pytest.approx(
        999 * 100
    )

    # Aucune exposition pendant la premiere nuit
    # Gain de 3 USD par part pendant la seconde nuit

    assert j["PnL_Overnight"].tolist() == [
        0,
        999 * 3
    ]

    # Gain intraday lors de la premiere seance
    # Aucune exposition apres la vente totale

    assert j["PnL_Intraday"].tolist() == [
        999 * 2,
        0
    ]


# ============================================================
# TESTS 4 et 5 - Detection des erreurs de calendrier
# ============================================================

@pytest.mark.parametrize("row", [0, 1])
def test_invalid_calendar(sample, row):

    # Cas 1 : decision et execution le meme jour
    # Cas 2 : rupture de la chronologie des seances

    sample.loc[row, "Date"] = pd.Timestamp(
        "2023-01-09" if row == 0
        else "2023-01-08"
    )

    # Le moteur doit refuser ces donnees
    with pytest.raises(
        ValueError,
        match="Calendrier"
    ):
        run_backtest(sample)


# ============================================================
# TEST 6 - Absence de fuite temporelle dans le signal
# ============================================================

def test_no_future_prices_in_signal(sample):

    # Premiere simulation
    first = run_backtest(sample).iloc[0]

    # Modification des informations futures
    sample.loc[0, "Open_t1"] = 150.0

    sample.loc[0, "Close_t1"] = 155.0

    sample.loc[1, "Close_t"] = 155.0

    sample.loc[1, "Prevision_simple"] = 0.004

    # Deuxieme simulation
    changed = run_backtest(sample).iloc[0]

    # La decision prise a t doit rester identique
    for col in [
        "Signal",
        "Target_Weight",
        "Reason"
    ]:

        assert first[col] == changed[col]

    # La quantite effectivement achetee peut changer
    # puisque le prix d'ouverture a change

    assert changed["Quantity"] < first["Quantity"]


# ============================================================
# TEST 7 - Seuil d'achat et gestion du risque GARCH
# ============================================================

def test_threshold_and_risk():

    # Prevision exactement egale au seuil
    decision = generate_signal(
        0.002,
        0.005,
        0
    )

    assert decision["Signal"] == "CASH"

    # Renforcement inferieur a la bande de 5 %
    decision = generate_signal(
        0.003,
        0.005,
        0.98
    )

    assert decision["Signal"] == "HOLD"

    # Hausse importante de la volatilite
    decision = generate_signal(
        0.003,
        0.025,
        0.80
    )

    assert decision["Signal"] == "REDUCE"

    # Verification du dimensionnement
    expected_weight = (
        0.15 / (0.025 * np.sqrt(252))
    )

    assert decision["Target_Weight"] == pytest.approx(
        expected_weight
    )


# ============================================================
# TEST 8 - Verification des benchmarks
# ============================================================

def test_benchmarks(sample):

    cash = run_backtest(
        sample,
        strategy=cash_strategy
    )

    bh = run_backtest(
        sample,
        strategy=buy_and_hold_strategy
    )

    # Strategie Cash
    assert (cash["Equity"] == 100000).all()

    assert (cash["Total_Cost"] == 0).all()

    # Strategie Buy & Hold
    # Un seul achat puis conservation

    assert bh["Quantity"].tolist() == [
        999,
        0
    ]

    assert bh["Shares"].tolist() == [
        999,
        999
    ]


# ============================================================
# TEST 9 - Verification sur les donnees reelles de validation
# ============================================================

def test_validation():

    # Chargement des donnees preparees
    df = pd.read_csv(
        INPUT,
        parse_dates=["Date", "Target_Date"]
    )

    # Chargement des prix de validation
    prices = pd.read_csv(
        PRICE_PATH,
        parse_dates=["Date"]
    ).sort_values("Date")

    # Verification des dimensions
    assert len(df) == 501

    assert len(prices) == 502

    # Verification des dates uniques
    assert prices["Date"].is_unique

    # Verification du calendrier des decisions
    assert (
        df["Date"].tolist()
        == prices["Date"].tolist()[:-1]
    )

    # Verification du calendrier des executions
    assert (
        df["Target_Date"].tolist()
        == prices["Date"].tolist()[1:]
    )

    # Verification du prix d'ouverture a t+1
    np.testing.assert_allclose(
        df["Open_t1"],
        prices["IWM_Open"].iloc[1:]
    )

    # Verification du prix de cloture a t+1
    np.testing.assert_allclose(
        df["Close_t1"],
        prices["IWM_Close"].iloc[1:]
    )

    # Verification du prix de cloture a t
    np.testing.assert_allclose(
        df["Close_t"],
        prices["IWM_Close"].iloc[:-1]
    )

    # Verification des deux scenarios de couts

    for mult in (1, 2):

        j = run_backtest(
            df,
            cost_multiplier=mult
        )

        # Interdiction de l'emprunt
        assert (j["Cash"] >= 0).all()

        # Interdiction de la vente a decouvert
        assert (j["Shares"] >= 0).all()

        # Verification des limites d'exposition
        for col in [
            "Target_Weight",
            "Exposure_Open",
            "Exposure_Close"
        ]:

            assert j[col].between(0, 1).all()

        # Reconstruction du capital
        equity = (
            100000
            + j["Net_PnL"].cumsum()
        )

        np.testing.assert_allclose(
            j["Equity"],
            equity,
            atol=0.01,
            rtol=0
        )

    # Verification supplementaire de l'absence de leakage
    # Comparaison du backtest partiel et du backtest complet

    short = run_backtest(
        df.iloc[:250]
    )

    full = run_backtest(df)

    pd.testing.assert_frame_equal(
        short,
        full.iloc[:250]
    )
    
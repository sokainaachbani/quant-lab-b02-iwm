import numpy as np


# ============================================================
# D06 - Strategie de trading
# B02 - IWM
# Random Forest + GARCH(1,1)
# ============================================================


# ============================================================
# 1. Parametres de la strategie
# ============================================================

INITIAL_CAPITAL = 100_000.0

TRANSACTION_FEE = 0.0005
SLIPPAGE = 0.0005

TRADING_DAYS = 252

TARGET_VOLATILITY = 0.15

REBALANCE_BAND = 0.05

# Cout estime d'un aller-retour
ENTRY_THRESHOLD = 2 * (
    TRANSACTION_FEE + SLIPPAGE
)


# ============================================================
# 2. Calcul de la fraction cible
# ============================================================

def calculate_target_weight(
    sigma,
    target_volatility=TARGET_VOLATILITY
):
    """
    Calcule la fraction cible du portefeuille
    selon la volatilite prevue par GARCH.
    """

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma doit etre positif et fini.")

    if not np.isfinite(target_volatility) or target_volatility <= 0:
        raise ValueError("Volatilite cible invalide.")

    # Annualisation de la volatilite
    annualized_volatility = sigma * np.sqrt(TRADING_DAYS)

    # Dimensionnement dynamique
    target_weight = (
        target_volatility / annualized_volatility
    )

    # Exposition comprise entre 0 et 100 %
    target_weight = np.clip(target_weight, 0.0, 1.0)

    return float(target_weight)


# ============================================================
# 3. Generation du signal de trading
# ============================================================

def generate_signal(
    prediction,
    sigma,
    current_weight
):
    """
    Genere une decision apres la cloture a t.

    Parametres
    ----------
    prediction : rendement simple prevu
    sigma : volatilite journaliere prevue
    current_weight : fraction actuellement investie

    Retour
    ------
    Dictionnaire contenant le signal,
    la fraction cible et la justification.
    """

    if not np.isfinite(prediction):
        raise ValueError("Prevision invalide.")

    if not 0 <= current_weight <= 1:
        raise ValueError("Exposition actuelle invalide.")

    # Calcul du poids cible selon le risque
    risk_weight = calculate_target_weight(sigma)

    # --------------------------------------------------------
    # Regle 1 : vente totale
    # --------------------------------------------------------

    if current_weight > 0 and prediction <= 0:

        signal = "SELL"
        target_weight = 0.0
        reason = "Prevision negative ou nulle"

    # --------------------------------------------------------
    # Regle 2 : reduction du risque
    # --------------------------------------------------------

    elif current_weight > risk_weight + 1e-12:

        signal = "REDUCE"
        target_weight = risk_weight
        reason = "Reduction de l'exposition selon GARCH"

    # --------------------------------------------------------
    # Regle 3 : ouverture d'une position
    # --------------------------------------------------------

    elif current_weight == 0 and prediction > ENTRY_THRESHOLD:

        signal = "BUY"
        target_weight = risk_weight
        reason = "Prevision superieure aux couts estimes"

    # --------------------------------------------------------
    # Regle 4 : renforcement de la position
    # --------------------------------------------------------

    elif (
        current_weight > 0
        and prediction > ENTRY_THRESHOLD
        and risk_weight - current_weight >= REBALANCE_BAND
    ):

        signal = "BUY"
        target_weight = risk_weight
        reason = "Renforcement de la position"

    # --------------------------------------------------------
    # Regle 5 : conservation de la position
    # --------------------------------------------------------

    elif current_weight > 0:

        signal = "HOLD"
        target_weight = current_weight
        reason = "Conservation de la position existante"

    # --------------------------------------------------------
    # Regle 6 : maintien en liquidites
    # --------------------------------------------------------

    else:

        signal = "CASH"
        target_weight = 0.0
        reason = "Prevision insuffisante pour acheter"

    return {
        "Signal": signal,
        "Target_Weight": target_weight,
        "Risk_Weight": risk_weight,
        "Reason": reason
    }


# ============================================================
# 4. Verification de la strategie
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("D06 - VERIFICATION DE LA STRATEGIE")
    print("=" * 60)

    print("\nCapital initial :", INITIAL_CAPITAL)

    print(
        "Seuil d'achat :",
        f"{ENTRY_THRESHOLD:.2%}"
    )

    print(
        "Volatilite cible annuelle :",
        f"{TARGET_VOLATILITY:.2%}"
    )

    print(
        "Bande de renforcement :",
        f"{REBALANCE_BAND:.2%}"
    )

    # Verification du dimensionnement
    print("\n1. TEST DU POSITION SIZING")

    for sigma in [0.005, 0.010, 0.015, 0.020, 0.025]:

        weight = calculate_target_weight(sigma)

        print(
            f"Sigma = {sigma:.2%} | "
            f"Exposition cible = {weight:.2%}"
        )

    # Verification des differents signaux
    print("\n2. TEST DES SIGNAUX")

    test_cases = [
        (0.0030, 0.015, 0.00, "BUY"),
        (-0.0010, 0.015, 0.60, "SELL"),
        (0.0010, 0.015, 0.50, "HOLD"),
        (0.0005, 0.015, 0.00, "CASH"),
        (0.0025, 0.025, 0.80, "REDUCE"),
        (0.0030, 0.010, 0.40, "BUY"),
        (0.0020, 0.015, 0.00, "CASH"),
    ]

    for prediction, sigma, current_weight, expected in test_cases:

        result = generate_signal(
            prediction=prediction,
            sigma=sigma,
            current_weight=current_weight
        )

        print("\nPrevision :", f"{prediction:.4%}")
        print("Sigma :", f"{sigma:.2%}")
        print("Exposition actuelle :", f"{current_weight:.2%}")
        print("Signal :", result["Signal"])
        print("Exposition cible :", f"{result['Target_Weight']:.2%}")
        print("Motif :", result["Reason"])

        assert result["Signal"] == expected
        assert 0 <= result["Target_Weight"] <= 1

    print("\nTous les tests de strategie sont valides.")
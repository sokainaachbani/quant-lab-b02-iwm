
import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA


def fit_arima(train_values, order=(1, 0, 1)):
    """
    Entraîne un modèle ARIMA sur les rendements historiques.
    """
    model = ARIMA(
        train_values,
        order=order,
        trend="c"
    )

    fitted_model = model.fit()

    return fitted_model


def rolling_forecast(train_values, validation_values, order=(1, 0, 1)):
    """
    Effectue des prévisions à un pas sur la validation.

    Après chaque prévision, la valeur réellement observée
    est ajoutée à l'historique pour prévoir la séance suivante.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        fitted_model = fit_arima(train_values, order)

        predictions = []

        for actual_value in validation_values:

            forecast = fitted_model.forecast(steps=1)

            predicted_value = float(
                np.asarray(forecast).reshape(-1)[0]
            )

            predictions.append(predicted_value)

            # Mise à jour avec la valeur réellement observée
            fitted_model = fitted_model.append(
                endog=np.array([actual_value]),
                refit=False
            )

    return np.array(predictions)


def calculate_metrics(actual, predicted):
    """
    Calcule les métriques de prévision.
    """

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    directional_accuracy = np.mean(
        np.sign(actual) == np.sign(predicted)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }

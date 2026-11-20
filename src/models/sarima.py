
import warnings
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX


def fit_sarima(
    train_values,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
):
    """
    Entraîne un modèle SARIMA.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            train_values,
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted_model = model.fit(disp=False)

    return fitted_model


def rolling_forecast_sarima(
    train_values,
    validation_values,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
):
    """
    Prévisions à un pas sur la validation.
    Mise à jour après chaque observation réelle.
    """

    fitted_model = fit_sarima(
        train_values,
        order=order,
        seasonal_order=seasonal_order
    )

    predictions = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for actual_value in validation_values:

            forecast = fitted_model.forecast(steps=1)

            predicted_value = float(
                np.asarray(forecast).reshape(-1)[0]
            )

            predictions.append(predicted_value)

            fitted_model = fitted_model.append(
                endog=np.array([actual_value]),
                refit=False
            )

    return np.array(predictions)

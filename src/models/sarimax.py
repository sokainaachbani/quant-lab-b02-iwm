
import warnings
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX


def fit_sarimax(
    train_values,
    train_exog,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
):
    """
    Entraîne un modèle SARIMAX avec une variable exogène.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            train_values,
            exog=train_exog,
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted_model = model.fit(disp=False)

    return fitted_model


def rolling_forecast_sarimax(
    train_values,
    train_exog,
    validation_values,
    validation_exog,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 5)
):
    """
    Prévisions à un pas sur la validation.
    Utilise SPY_Return_lag1 comme variable exogène.
    """

    train_exog = np.asarray(train_exog, dtype=float).reshape(-1, 1)
    validation_exog = np.asarray(validation_exog, dtype=float).reshape(-1, 1)

    if len(train_values) != len(train_exog):
        raise ValueError("Les dimensions des données train ne correspondent pas.")

    if len(validation_values) != len(validation_exog):
        raise ValueError("Les dimensions des données validation ne correspondent pas.")

    if not np.isfinite(train_values).all() or not np.isfinite(train_exog).all():
        raise ValueError("Les données train contiennent des valeurs invalides.")

    if not np.isfinite(validation_values).all() or not np.isfinite(validation_exog).all():
        raise ValueError("Les données validation contiennent des valeurs invalides.")

    fitted_model = fit_sarimax(
        train_values,
        train_exog,
        order=order,
        seasonal_order=seasonal_order
    )

    predictions = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for i, actual_value in enumerate(validation_values):

            current_exog = validation_exog[i:i + 1]

            forecast = fitted_model.forecast(
                steps=1,
                exog=current_exog
            )

            predicted_value = float(
                np.asarray(forecast).reshape(-1)[0]
            )

            predictions.append(predicted_value)

            fitted_model = fitted_model.append(
                endog=np.array([actual_value]),
                exog=current_exog,
                refit=False
            )

    return np.array(predictions)

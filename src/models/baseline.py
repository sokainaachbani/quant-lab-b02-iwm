
import pandas as pd


def generate_baseline(history, future, period_name, window=20):
    """
    Génère des prévisions à un jour :
    - Naive
    - Historical Mean
    - Moving Average (20 séances)
    """

    history_values = history["IWM_Return"].astype(float).tolist()

    if not history_values:
        raise ValueError("L'historique est vide.")

    if len(history_values) < window:
        raise ValueError("Historique insuffisant pour la moyenne mobile.")

    predictions = []

    for _, row in future.iterrows():

        # Prévisions calculées uniquement avec le passé
        naive = history_values[-1]

        historical_mean = sum(history_values) / len(history_values)

        moving_average = (
            sum(history_values[-window:]) / window
        )

        predictions.append({
            "Date": row["Date"],
            "Actual_Return": float(row["IWM_Return"]),
            "Naive_Forecast": naive,
            "Historical_Mean_Forecast": historical_mean,
            "Moving_Average_Forecast": moving_average,
            "Period": period_name
        })

        # La réalisation devient disponible après la prévision
        history_values.append(float(row["IWM_Return"]))

    return pd.DataFrame(predictions)

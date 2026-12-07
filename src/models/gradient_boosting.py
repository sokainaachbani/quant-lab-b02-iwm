"""
D05 - Gradient Boosting Regressor (scikit-learn)
B02 - IWM

Raw (unscaled) features.
"""

from sklearn.ensemble import GradientBoostingRegressor

from src.ml_common import RANDOM_STATE


KEY = "gradient_boosting"
NAME = "Gradient Boosting"
FAMILY = "Machine Learning"
DEFAULT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0,
}


def build_model(params, seed=RANDOM_STATE):
    return GradientBoostingRegressor(**params, random_state=seed)

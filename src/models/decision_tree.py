"""
D05 - Decision Tree Regressor
B02 - IWM

Raw (unscaled) features, as for the historical Random Forest.
"""

from sklearn.tree import DecisionTreeRegressor

from src.ml_common import RANDOM_STATE


KEY = "decision_tree"
NAME = "Decision Tree"
FAMILY = "Machine Learning"
DEFAULT_PARAMS = {
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
}


def build_model(params, seed=RANDOM_STATE):
    return DecisionTreeRegressor(**params, random_state=seed)

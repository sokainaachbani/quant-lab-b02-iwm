"""
D05 - XGBoost Regressor
B02 - IWM

Raw (unscaled) features, CPU "hist" tree method.
DEFAULT_PARAMS reproduce the XGBoost library defaults explicitly.
"""

from xgboost import XGBRegressor

from src.ml_common import RANDOM_STATE


KEY = "xgboost"
NAME = "XGBoost"
FAMILY = "Machine Learning"
DEFAULT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.3,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
}

N_JOBS = 4


def build_model(params, seed=RANDOM_STATE):
    return XGBRegressor(
        **params,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=N_JOBS,
    )

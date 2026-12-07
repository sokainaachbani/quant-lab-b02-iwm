"""
D05 - Lasso Regression (L1 penalty)
B02 - IWM
"""

from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml_common import RANDOM_STATE


KEY = "lasso"
NAME = "Lasso"
FAMILY = "Linear"
DEFAULT_PARAMS = {"alpha": 1.0}

MAX_ITER = 50_000


def build_model(params, seed=RANDOM_STATE):
    return make_pipeline(
        StandardScaler(),
        Lasso(alpha=params["alpha"], max_iter=MAX_ITER, random_state=seed),
    )

"""
D05 - Linear Regression (OLS)
B02 - IWM

Unregularized reference of the linear family. No hyperparameter:
not optimized with Optuna. StandardScaler inside the Pipeline (fitted on
the training data of each fit) only for consistency with the other
linear models; OLS predictions are invariant to it.
"""

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml_common import RANDOM_STATE


KEY = "ols"
NAME = "Linear Regression (OLS)"
FAMILY = "Linear"
DEFAULT_PARAMS = {}


def build_model(params=None, seed=RANDOM_STATE):
    return make_pipeline(StandardScaler(), LinearRegression())

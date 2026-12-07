"""
D05 - Elastic Net (L1 + L2 penalties)
B02 - IWM
"""

from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml_common import RANDOM_STATE


KEY = "elastic_net"
NAME = "Elastic Net"
FAMILY = "Linear"
DEFAULT_PARAMS = {"alpha": 1.0, "l1_ratio": 0.5}

MAX_ITER = 50_000


def build_model(params, seed=RANDOM_STATE):
    return make_pipeline(
        StandardScaler(),
        ElasticNet(
            alpha=params["alpha"],
            l1_ratio=params["l1_ratio"],
            max_iter=MAX_ITER,
            random_state=seed,
        ),
    )

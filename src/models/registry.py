"""
D05 - Registry of the 11 benchmark models
B02 - IWM

Each model module exposes KEY, NAME, FAMILY, DEFAULT_PARAMS and
build_model(params, seed). Ridge, Random Forest and MLP keep their
historical scripts; their benchmark specification is appended to them.
"""

from dataclasses import dataclass
from types import ModuleType

from src.models import (
    decision_tree,
    elastic_net,
    gradient_boosting,
    gru_model,
    lasso_model,
    linear_regression,
    lstm_model,
    mlp_model,
    random_forest,
    ridge_model,
    xgboost_model,
)


HISTORICAL_RESULTS = {
    "ridge": {
        "predictions": "results/ml/ridge/ridge_validation_predictions.csv",
        "comparison": "results/ml/ridge/ridge_comparison.csv",
        "model": "models/ridge_best.joblib",
    },
    "random_forest": {
        "predictions": "results/ml/random_forest/rf_validation_predictions.csv",
        "comparison": "results/ml/random_forest/rf_comparison.csv",
        "model": "models/random_forest_best.joblib",
    },
    "mlp": {
        "predictions": "results/ml/mlp/mlp_validation_predictions.csv",
        "comparison": "results/ml/mlp/mlp_comparison.csv",
        "model": "models/mlp_best.pt",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    module: ModuleType
    optimizable: bool = True

    @property
    def key(self):
        return self.module.KEY

    @property
    def name(self):
        return self.module.NAME

    @property
    def family(self):
        return self.module.FAMILY

    @property
    def default_params(self):
        return dict(self.module.DEFAULT_PARAMS)

    @property
    def historical_params(self):
        return getattr(self.module, "HISTORICAL_PARAMS", None)

    @property
    def is_torch(self):
        return self.family == "Deep Learning"

    @property
    def is_sequence(self):
        return self.key in ("lstm", "gru")

    def build(self, params, seed=42):
        return self.module.build_model(params, seed=seed)


MODEL_SPECS = {
    spec.key: spec
    for spec in [
        ModelSpec(linear_regression, optimizable=False),
        ModelSpec(ridge_model),
        ModelSpec(lasso_model),
        ModelSpec(elastic_net),
        ModelSpec(decision_tree),
        ModelSpec(random_forest),
        ModelSpec(gradient_boosting),
        ModelSpec(xgboost_model),
        ModelSpec(mlp_model),
        ModelSpec(lstm_model),
        ModelSpec(gru_model),
    ]
}

OPTIMIZABLE_KEYS = [k for k, s in MODEL_SPECS.items() if s.optimizable]


def get_spec(key):
    if key not in MODEL_SPECS:
        raise KeyError(f"Modèle inconnu : {key}. Choix : {list(MODEL_SPECS)}")
    return MODEL_SPECS[key]

"""
D05 - GRU Regressor (PyTorch)
B02 - IWM

Same inputs, outputs and training protocol as the LSTM
(see src/models/lstm_model.py and src/models/torch_models.py).
"""

from src.ml_common import RANDOM_STATE
from src.models.torch_models import TorchSequenceRegressor


KEY = "gru"
NAME = "GRU"
FAMILY = "Deep Learning"
DEFAULT_PARAMS = {
    "sequence_length": 20,
    "hidden_size": 32,
    "num_layers": 1,
    "dropout": 0.0,
    "learning_rate": 1e-3,
    "batch_size": 64,
}


def build_model(params, seed=RANDOM_STATE, panel=None):
    return TorchSequenceRegressor("gru", params, panel=panel, seed=seed)

"""
D05 - LSTM Regressor (PyTorch)
B02 - IWM

Input: windows of 10, 20 or 30 sessions of the 30 features, ending at
the close of the decision date t. Output: IWM_Return(t+1).
Training protocol: see src/models/torch_models.py.
"""

from src.ml_common import RANDOM_STATE
from src.models.torch_models import TorchSequenceRegressor


KEY = "lstm"
NAME = "LSTM"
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
    return TorchSequenceRegressor("lstm", params, panel=panel, seed=seed)

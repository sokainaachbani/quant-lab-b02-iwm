"""
D05 - PyTorch regressors (MLP, LSTM, GRU) with a scikit-learn-like API
B02 - IWM

Common training protocol for the three deep learning models:
- Input features standardized with a scaler fitted on the training
  samples passed to fit() only.
- Target standardized with the mean / std of the training samples
  (predictions are transformed back to decimal returns).
- MSE loss, Adam optimizer, gradient clipping (max norm = 1.0).
- Early stopping on the last `es_fraction` of the training samples
  (chronological hold-out, never the Validation or Test split), with
  restoration of the best checkpoint.
- fit(X, y, n_epochs=k) trains on all samples for exactly k epochs
  (used for the final refit on Train, with k chosen by cross-validation).

X is always a DataFrame of the 30 raw features indexed by decision Date.
Sequence models use X.index to build windows from the feature panel.
"""

from pathlib import Path
import copy

import numpy as np
import torch
import torch.nn as nn

from src.ml_common import RANDOM_STATE, set_seed
from src.models.mlp_model import MLPRegressorTorch
from src.models.sequence_utils import build_feature_panel, make_windows


MAX_EPOCHS = 200
PATIENCE = 20
MIN_DELTA = 1e-4
ES_FRACTION = 0.15
CLIP_NORM = 1.0


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parse_hidden_layers(value):
    """'64-32' -> (64, 32); tuples / lists are returned as tuples."""

    if isinstance(value, str):
        return tuple(int(v) for v in value.split("-"))

    return tuple(int(v) for v in value)


# ============================================================
# 1. ARCHITECTURES
# ============================================================

class RecurrentRegressorNet(nn.Module):
    """
    LSTM or GRU encoder followed by a linear head on the last hidden
    state (the state at the close of the decision date t).
    """

    def __init__(self, cell, input_size, hidden_size, num_layers, dropout):
        super().__init__()

        rnn_class = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]

        self.rnn = rnn_class(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        last_state = output[:, -1, :]
        return self.head(self.dropout(last_state)).squeeze(-1)


# ============================================================
# 2. TRAINING LOOP
# ============================================================

def _batches(n, batch_size, generator):
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def train_network(
    net,
    X,
    y,
    X_es=None,
    y_es=None,
    *,
    learning_rate,
    weight_decay,
    batch_size,
    seed,
    max_epochs=MAX_EPOCHS,
    patience=PATIENCE,
    n_epochs=None,
):
    """
    Train `net` on tensors (X, y).

    With n_epochs=None, early stopping is monitored on (X_es, y_es)
    (MAE) and the best checkpoint is restored. Otherwise the network is
    trained for exactly n_epochs epochs.
    """

    generator = torch.Generator().manual_seed(seed)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    use_early_stopping = n_epochs is None
    total_epochs = max_epochs if use_early_stopping else int(n_epochs)

    best_metric = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    best_epoch = total_epochs
    patience_counter = 0
    epochs_run = 0

    for epoch in range(1, total_epochs + 1):
        net.train()
        for idx in _batches(len(X), batch_size, generator):
            optimizer.zero_grad()
            loss = criterion(net(X[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), CLIP_NORM)
            optimizer.step()

        epochs_run = epoch

        if not use_early_stopping:
            continue

        net.eval()
        with torch.no_grad():
            es_mae = float(torch.mean(torch.abs(net(X_es) - y_es)).item())

        if es_mae < best_metric - MIN_DELTA:
            best_metric = es_mae
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if use_early_stopping:
        net.load_state_dict(best_state)

    return {
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "early_stopping_mae_scaled": (
            best_metric if use_early_stopping else None
        ),
    }


# ============================================================
# 3. SKLEARN-LIKE WRAPPERS
# ============================================================

class _TorchRegressorBase:

    kind = None

    def __init__(
        self,
        params,
        seed=RANDOM_STATE,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        es_fraction=ES_FRACTION,
    ):
        self.params = dict(params)
        self.seed = int(seed)
        self.max_epochs = max_epochs
        self.patience = patience
        self.es_fraction = es_fraction

        self.net_ = None
        self.feature_cols_ = None
        self.x_mean_ = None
        self.x_scale_ = None
        self.y_mean_ = None
        self.y_std_ = None
        self.training_info_ = None

    # -- To be implemented by subclasses --------------------------------

    def _build_net(self, input_dim):
        raise NotImplementedError

    def _inputs(self, X):
        """Return (array, valid_mask) of scaled network inputs."""
        raise NotImplementedError

    # -- Common logic ----------------------------------------------------

    def _fit_scaler(self, X):
        values = X.to_numpy(dtype=np.float64)
        self.x_mean_ = values.mean(axis=0)
        scale = values.std(axis=0, ddof=0)
        scale[scale == 0] = 1.0
        self.x_scale_ = scale

    def _scale(self, values):
        return ((values - self.x_mean_) / self.x_scale_).astype(np.float32)

    def fit(self, X, y, n_epochs=None):
        set_seed(self.seed)

        self.feature_cols_ = list(X.columns)
        self._fit_scaler(X)

        inputs, valid = self._inputs(X)
        targets = np.asarray(y, dtype=np.float64)[valid]
        inputs = inputs[valid]

        if len(targets) < 20:
            raise ValueError("Trop peu d'échantillons d'entraînement.")

        self.y_mean_ = float(targets.mean())
        self.y_std_ = float(targets.std(ddof=0)) or 1.0
        targets = ((targets - self.y_mean_) / self.y_std_).astype(np.float32)

        self.net_ = self._build_net(inputs.shape[-1])

        X_t = torch.from_numpy(inputs)
        y_t = torch.from_numpy(targets)

        if n_epochs is None:
            n_es = max(int(round(len(y_t) * self.es_fraction)), 10)
            split = len(y_t) - n_es
            info = train_network(
                self.net_,
                X_t[:split], y_t[:split],
                X_t[split:], y_t[split:],
                learning_rate=self.params["learning_rate"],
                weight_decay=self.params.get("weight_decay", 0.0),
                batch_size=int(self.params["batch_size"]),
                seed=self.seed,
                max_epochs=self.max_epochs,
                patience=self.patience,
            )
        else:
            info = train_network(
                self.net_,
                X_t, y_t,
                learning_rate=self.params["learning_rate"],
                weight_decay=self.params.get("weight_decay", 0.0),
                batch_size=int(self.params["batch_size"]),
                seed=self.seed,
                n_epochs=n_epochs,
            )

        info["n_training_samples"] = int(len(y_t))
        self.training_info_ = info

        return self

    @property
    def best_epoch_(self):
        return self.training_info_["best_epoch"]

    @property
    def n_params_(self):
        return count_params(self.net_)

    def predict(self, X):
        if self.net_ is None:
            raise RuntimeError("Modèle non entraîné.")

        if list(X.columns) != self.feature_cols_:
            raise ValueError("Colonnes différentes de l'entraînement.")

        inputs, valid = self._inputs(X)

        if not valid.all():
            raise ValueError(
                "Historique insuffisant pour certaines dates de prédiction."
            )

        self.net_.eval()
        with torch.no_grad():
            scaled = self.net_(torch.from_numpy(inputs)).numpy()

        return scaled.astype(np.float64) * self.y_std_ + self.y_mean_

    # -- Persistence -------------------------------------------------------

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "kind": self.kind,
                "params": self.params,
                "seed": self.seed,
                "feature_cols": self.feature_cols_,
                "x_mean": self.x_mean_,
                "x_scale": self.x_scale_,
                "y_mean": self.y_mean_,
                "y_std": self.y_std_,
                "training_info": self.training_info_,
                "state_dict": self.net_.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path, **kwargs):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        model_class = {
            "mlp": TorchMLPRegressor,
            "lstm": TorchSequenceRegressor,
            "gru": TorchSequenceRegressor,
        }[checkpoint["kind"]]

        if model_class is TorchSequenceRegressor:
            model = model_class(
                checkpoint["kind"], checkpoint["params"],
                seed=checkpoint["seed"], **kwargs,
            )
        else:
            model = model_class(
                checkpoint["params"], seed=checkpoint["seed"], **kwargs,
            )

        model.feature_cols_ = checkpoint["feature_cols"]
        model.x_mean_ = checkpoint["x_mean"]
        model.x_scale_ = checkpoint["x_scale"]
        model.y_mean_ = checkpoint["y_mean"]
        model.y_std_ = checkpoint["y_std"]
        model.training_info_ = checkpoint["training_info"]

        model.net_ = model._build_net(len(model.feature_cols_))
        model.net_.load_state_dict(checkpoint["state_dict"])
        model.net_.eval()

        return model


class TorchMLPRegressor(_TorchRegressorBase):
    """MLP on tabular features (one observation = one decision date)."""

    kind = "mlp"

    def _build_net(self, input_dim):
        return MLPRegressorTorch(
            input_dim,
            parse_hidden_layers(self.params["hidden_layers"]),
        )

    def _inputs(self, X):
        values = self._scale(X.to_numpy(dtype=np.float64))
        return values, np.ones(len(values), dtype=bool)


class TorchSequenceRegressor(_TorchRegressorBase):
    """
    LSTM / GRU on windows of `sequence_length` trading days ending at
    each decision date.
    """

    def __init__(self, cell, params, panel=None, **kwargs):
        if cell not in ("lstm", "gru"):
            raise ValueError(f"Cellule inconnue : {cell}")

        super().__init__(params, **kwargs)
        self.kind = cell
        self._panel = panel

    @property
    def panel(self):
        if self._panel is None:
            self._panel = build_feature_panel()
        return self._panel

    def _build_net(self, input_dim):
        return RecurrentRegressorNet(
            cell=self.kind,
            input_size=input_dim,
            hidden_size=int(self.params["hidden_size"]),
            num_layers=int(self.params["num_layers"]),
            dropout=float(self.params["dropout"]),
        )

    def _inputs(self, X):
        panel = self.panel[self.feature_cols_]
        scaled_panel = self._scale(panel.to_numpy(dtype=np.float64))

        return make_windows(
            scaled_panel,
            panel.index,
            X.index,
            int(self.params["sequence_length"]),
        )

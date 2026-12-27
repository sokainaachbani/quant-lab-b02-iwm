"""MLP B02. Les paramètres et dates viennent du D05, les essais restent en mémoire."""

import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from threading import Lock

import numpy as np
import pandas as pd

from .comparaison import matrices_ml, valeurs

POIDS = "models/optimized/mlp.pt"
REFERENCE = "results/ml/optimized/predictions/mlp_optimized_validation_predictions.csv"
OPTUNA = "results/optimization/best_params.csv"
EMPREINTE = "8f2c4d43a1a1b6da995b8d196195d6792cb81295910859b0ace991a934343281"
VERROU = Lock()


def reglages(contenu, table):
    """Contrôler les deux sources, y compris les cinq époques de la validation interne."""
    try:
        modele = json.loads(contenu)["models"]["mlp"]
        p = modele["hyperparameters"]
        ligne = table[table.Model == "mlp"].iloc[0]
        epochs = json.loads(ligne.Best_Epochs)
        if (
            set(p) != {"learning_rate", "batch_size", "weight_decay", "hidden_layers"}
            or p != json.loads(ligne.Best_Params)
            or p["hidden_layers"] != "64-32"
            or type(p["batch_size"]) is not int
            or p["batch_size"] != 32
            or not 0 < p["learning_rate"] < 1
            or not 0 <= p["weight_decay"] < 1
            or modele["seed"] != 42
            or modele["sha256"] != EMPREINTE
            or len(epochs) != 5
            or any(type(i) is not int or not 1 <= i <= 200 for i in epochs)
            or int(np.median(epochs)) != modele["final_epochs"]
            or modele["final_epochs"] != 1
            or modele["best_trial"] != ligne.Best_Trial
        ):
            raise ValueError
        return dict(params=p, epochs=epochs, final=modele["final_epochs"], seed=modele["seed"])
    except (KeyError, ValueError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError(
            "Le manifeste et les essais Optuna doivent correspondre au MLP B02 du D05."
        ) from exc


def _entrainer(x, y, cfg):
    """Observer les sorties avant chaque mise à jour, sans remplacer la boucle du D05."""
    import torch
    from src.models.torch_models import TorchMLPRegressor, _batches

    p = cfg["params"]
    generateur = torch.Generator().manual_seed(cfg["seed"])
    lots = iter(_batches(len(x), p["batch_size"], generateur))
    suivi = []

    class MLPObserve(TorchMLPRegressor):
        def _build_net(self, input_dim):
            net = super()._build_net(input_dim)
            cible = torch.from_numpy(((y - self.y_mean_) / self.y_std_).astype(np.float32))
            entrees = torch.from_numpy(self._inputs(x)[0])

            def observer(module, args, sortie):
                if not module.training:
                    return
                idx = next(lots, None)
                if idx is None or not torch.equal(args[0], entrees[idx]):
                    raise ValueError("L’ordre des lots du D05 a changé.")
                perte = torch.nn.functional.mse_loss(sortie.detach(), cible[idx]).item()
                suivi.append((len(suivi) + 1, len(idx), perte))

            self.sonde = net.register_forward_hook(observer)
            return net

    modele = MLPObserve(p, seed=cfg["seed"])
    modele.fit(x, y, n_epochs=cfg["final"])
    modele.sonde.remove()
    if sum(l[1] for l in suivi) != len(x) or modele.training_info_["epochs_run"] != cfg["final"]:
        raise ValueError("Les lots ne couvrent pas l’époque du D05.")
    return modele, pd.DataFrame(suivi, columns=["Lot", "Observations", "MSE_standardisee"])


def _rejouer(fichier, cfg, noms):
    """N’accepter que le checkpoint B02 connu, chargé sur CPU en mode restreint."""
    import torch
    from src.models.torch_models import TorchMLPRegressor

    donnees = Path(fichier).read_bytes()
    if hashlib.sha256(donnees).hexdigest() != EMPREINTE:
        raise ValueError("Le fichier mlp.pt diffère du modèle B02 vérifié.")
    if not hasattr(torch.serialization, "safe_globals") or not hasattr(np, "_core"):
        raise ValueError("Pour la relecture, utilise les versions NumPy et PyTorch du D05.")
    autorises = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(autorises):
        f = torch.load(io.BytesIO(donnees), map_location="cpu", weights_only=True)
    if (
        f["kind"] != "mlp"
        or f["feature_cols"] != noms
        or f["params"] != cfg["params"]
        or f["seed"] != cfg["seed"]
        or f["training_info"]["epochs_run"] != cfg["final"]
    ):
        raise ValueError("Les réglages du checkpoint ne correspondent pas au manifeste.")
    modele = TorchMLPRegressor(f["params"], seed=f["seed"])
    for nom in ("feature_cols", "x_mean", "x_scale", "y_mean", "y_std", "training_info"):
        setattr(modele, nom + "_", f[nom])
    modele.net_ = modele._build_net(len(noms))
    modele.net_.load_state_dict(f["state_dict"])
    return modele, None


def calculer(base, train, val, cfg, *, fichier=None):
    import torch

    noms, xt, y, xv = matrices_ml(base, train, val)
    if len(y) != 1237 or len(xv) != 501:
        raise ValueError("Le MLP B02 attend 1 237 observations Train et 501 séances de validation.")
    x = pd.DataFrame(
        xt, columns=noms, index=pd.DatetimeIndex(train.Date.sort_values(), name="Date")
    )
    v = pd.DataFrame(xv, columns=noms, index=pd.DatetimeIndex(base.Date, name="Date"))
    with VERROU:
        debut = perf_counter()
        if fichier is None:
            modele, pertes = _entrainer(x, y, cfg)
        else:
            modele, pertes = _rejouer(fichier, cfg, noms)
        temps = perf_counter() - debut
    previsions = valeurs(modele.predict(v))
    if modele.n_params_ != 4097:
        raise ValueError("Architecture différente de 30 → 64 → 32 → 1.")
    # Les activations sont observées sur le même lot de 501 lignes que predict().
    couches = modele.net_.net
    with torch.no_grad():
        z = torch.from_numpy(modele._inputs(v)[0])
        activations = [z.numpy()]
        sommes, poids, biais = [], [], []
        for i in (0, 2, 4):
            couche = couches[i]
            poids.append(couche.weight.detach().numpy().copy())
            biais.append(couche.bias.detach().numpy().copy())
            z = couche(z)
            sommes.append(z.numpy())
            if i < 4:
                z = couches[i + 1](z)
            activations.append(z.numpy())
    retour = activations[-1][:, 0].astype(float) * modele.y_std_ + modele.y_mean_
    if not np.allclose(retour, previsions, rtol=0, atol=1e-10):
        raise ValueError("Le parcours du réseau diffère de sa prévision.")
    return dict(
        base=base.copy(),
        previsions=previsions,
        noms=noms,
        brut=xv,
        activations=activations,
        sommes=sommes,
        poids=poids,
        biais=biais,
        moyenne=modele.y_mean_,
        ecart=modele.y_std_,
        parametres=modele.n_params_,
        pertes=pertes,
        temps=temps,
        cfg=cfg,
        nom="MLP · essai local" if fichier is None else "MLP · modèle gelé",
    )


def contributions(e, ligne, couche, neurone):
    """Termes de la somme pondérée d’un neurone, avant activation."""
    if not (
        0 <= ligne < len(e["base"]) and 0 <= couche < 3 and 0 <= neurone < len(e["biais"][couche])
    ):
        raise ValueError("Séance, couche ou neurone hors limites.")
    valeurs_entree = e["activations"][couche][ligne].astype(float)
    w = e["poids"][couche][neurone].astype(float)
    noms = e["noms"] if couche == 0 else [f"Neurone {i+1}" for i in range(len(w))]
    tab = pd.DataFrame(
        {"Entrée": noms, "Valeur": valeurs_entree, "Poids": w, "Produit": valeurs_entree * w}
    )
    return tab.sort_values("Produit", key=abs, ascending=False, kind="stable").reset_index(
        drop=True
    )

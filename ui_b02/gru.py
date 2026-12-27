"""GRU B02 du D05. Entraînement sur Train et lecture des états en mode évaluation."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from .comparaison import scores, valeurs, RF
from .lstm import donnees
from .mlp import VERROU

NOM = "GRU · essai local"


def reglages(contenu, table):
    """Cette vue explique l'architecture à deux couches du D05 optimisé."""
    try:
        m = json.loads(contenu)["models"]["gru"]
        ligne = table.loc[table.Model == "gru"].squeeze(axis=0)
        p = m["hyperparameters"]
        epochs = json.loads(ligne.Best_Epochs)
        if (
            p != json.loads(ligne.Best_Params)
            or set(p)
            != {
                "sequence_length",
                "hidden_size",
                "num_layers",
                "batch_size",
                "learning_rate",
                "dropout",
            }
            or [p[k] for k in ("sequence_length", "hidden_size", "num_layers", "batch_size")]
            != [30, 32, 2, 128]
            or any(
                type(p[k]) is not int
                for k in ("sequence_length", "hidden_size", "num_layers", "batch_size")
            )
            or not 0 <= p["dropout"] < 1
            or not 0 < p["learning_rate"] < 1
            or m["seed"] != 42
            or m["best_trial"] != ligne.Best_Trial
            or len(epochs) != 5
            or any(type(i) is not int or not 1 <= i <= 200 for i in epochs)
            or int(np.median(epochs)) != m["final_epochs"]
            or m["final_epochs"] != 8
        ):
            raise ValueError
        return dict(params=p, seed=m["seed"], epochs=epochs, final=m["final_epochs"])
    except (TypeError, ValueError, AttributeError, KeyError, IndexError) as exc:
        raise ValueError("Vérifie le manifeste et les paramètres Optuna du GRU B02.") from exc


def _ajuster(x, y, panel, cfg):
    """Mesurer la MSE avant chaque mise à jour sans modifier le code d'entraînement."""
    import torch
    from src.models.torch_models import TorchSequenceRegressor, _batches

    p = cfg["params"]
    suivi = []

    class GRUObserve(TorchSequenceRegressor):
        def _build_net(self, input_dim):
            net = super()._build_net(input_dim)
            seq, valid = self._inputs(x)
            if not np.array_equal(valid, np.arange(len(x)) >= p["sequence_length"] - 1):
                raise ValueError("Historique de Train incomplet ou décalé.")
            reference = torch.from_numpy(seq[valid])
            cible = torch.from_numpy(((y[valid] - self.y_mean_) / self.y_std_).astype(np.float32))
            generateur = torch.Generator().manual_seed(cfg["seed"])
            lots = (
                (ep, lot, idx)
                for ep in range(1, cfg["final"] + 1)
                for lot, idx in enumerate(_batches(len(cible), p["batch_size"], generateur), 1)
            )

            def sonde(module, args, sortie):
                if not module.training:
                    return
                etape = next(lots, None)
                if etape is None or not torch.equal(args[0], reference[etape[2]]):
                    raise ValueError("Les fenêtres reçues par le réseau diffèrent des lots du D05.")
                ep, lot, idx = etape
                perte = torch.nn.functional.mse_loss(sortie.detach(), cible[idx]).item()
                suivi.append((ep, lot, len(suivi) + 1, len(idx), perte))

            self.crochet = net.register_forward_hook(sonde)
            return net

    modele = GRUObserve("gru", p, panel=panel, seed=cfg["seed"])
    modele.fit(x, y, n_epochs=cfg["final"])
    modele.crochet.remove()
    pertes = pd.DataFrame(suivi, columns=["Epoque", "Lot", "Mise_a_jour", "Fenetres", "MSE"])
    if (
        pertes.groupby("Epoque").Fenetres.sum().tolist() != [1208] * cfg["final"]
        or not np.isfinite(pertes.MSE).all()
        or modele.n_params_ != 12513
    ):
        raise ValueError("L’entraînement ne correspond pas au protocole du D05.")
    return modele, pertes


def _portes(modele, seq, prev):
    """Décomposer nn.GRU de PyTorch. La remise à zéro pondère la projection récurrente, biais inclus."""
    import torch
    from torch.nn.functional import linear

    net = modele.net_
    net.eval()
    couches = []
    with torch.no_grad():
        entrees = torch.from_numpy(seq)
        attendu, hn = net.rnn(entrees)
        for j in range(net.rnn.num_layers):

            def lire(nom):
                return getattr(net.rnn, nom + "_l" + str(j))

            h = entrees.new_zeros(len(seq), net.rnn.hidden_size)
            sorties = []
            proj = linear(entrees, lire("weight_ih"), lire("bias_ih"))
            for a in proj.unbind(1):
                xr, xz, xn = a.chunk(3, dim=1)
                hr, hz, hn_aff = linear(h, lire("weight_hh"), lire("bias_hh")).chunk(3, dim=1)
                r = (xr + hr).sigmoid()
                z = (xz + hz).sigmoid()
                n = (xn + r * hn_aff).tanh()
                h = z * h + (1 - z) * n
                sorties.append(torch.stack([r, z, xn, hn_aff, n, h], dim=-1))
            etats = torch.stack(sorties, dim=1)
            couches.append(etats.numpy())
            entrees = etats[:, :, :, -1]
            if not torch.allclose(h, hn[j], atol=5e-6, rtol=1e-5):
                raise ValueError("Écart entre les états reconstruits et le GRU.")
        if not torch.allclose(entrees, attendu, atol=5e-6, rtol=1e-5):
            raise ValueError("Les sorties intermédiaires diffèrent du GRU.")
        y = net.head(entrees[:, -1]).squeeze(-1).numpy().astype(float)
        if not np.allclose(y * modele.y_std_ + modele.y_mean_, prev, atol=1e-8, rtol=0):
            raise ValueError("La sortie reconstruite ne reproduit pas les prévisions.")
    return couches


def calculer(base, train, val, cfg):
    with VERROU:
        x, y, v, panel = donnees(base, train, val)
        debut = perf_counter()
        modele, pertes = _ajuster(x, y, panel, cfg)
        duree = perf_counter() - debut
        prev = valeurs(modele.predict(v))
        seq, valid = modele._inputs(v)
        if not valid.all() or seq.shape != (501, 30, 30):
            raise ValueError("Fenêtres incomplètes en validation.")
        etats = _portes(modele, seq, prev)
    return dict(
        base=base.copy(),
        cfg=cfg,
        previsions=prev,
        pertes=pertes,
        temps=duree,
        seq=seq,
        panel=panel,
        etats=etats,
        n=modele.training_info_["n_training_samples"],
        moyenne=modele.y_mean_,
        ecart=modele.y_std_,
        poids=modele.net_.head.weight.detach().numpy()[0].copy(),
        biais=modele.net_.head.bias.item(),
    )


def fenetre(e, ligne):
    if not 0 <= ligne < len(e["base"]):
        raise ValueError("Séance absente de la validation.")
    panel = e["panel"]
    fin = panel.index.get_loc(e["base"].Date.iloc[ligne]) + 1
    brut = panel.iloc[fin - 30 : fin]
    standard = pd.DataFrame(e["seq"][ligne], index=brut.index, columns=brut.columns)
    return brut, standard


def memoire(e, ligne, couche, unite):
    if not (0 <= couche < 2 and 0 <= unite < 32):
        raise ValueError("Couche ou unité hors limites.")
    dates = fenetre(e, ligne)[0].index
    d = pd.DataFrame(
        e["etats"][couche][ligne, :, unite].astype(float),
        columns=["Reset", "Update", "Entree_proj", "Passe_proj", "Candidate", "Etat_cache"],
    )
    d.insert(0, "Date", dates)
    d.insert(1, "Etape", np.arange(1, len(d) + 1))
    d["Precedent"] = d.Etat_cache.shift(1, fill_value=0)
    d["Conserve"] = d.Update * d.Precedent
    d["Ajout"] = (1 - d.Update) * d.Candidate
    return d


def bilan(base, essai, pred):
    """La direction porte sur le signe du rendement. Un zéro ne prédit ni hausse ni baisse."""
    series = {NOM: essai["previsions"]}
    series.update({k: pred[k] for k in ("LSTM", "MLP", RF) if k in pred})
    df = scores(base.Realise, series)
    reel = np.sign(valeurs(base.Realise))
    signes = np.sign(np.stack([valeurs(p) for p in series.values()]))
    for signe, libelle in [(1, "Hausses"), (-1, "Baisses")]:
        masque = reel == signe
        df[libelle + " prévues"] = (signes == signe).sum(axis=1)
        df[libelle + " trouvées"] = (signes[:, masque] == signe).sum(axis=1)
        df[libelle + " détectées (%)"] = (
            100 * df[libelle + " trouvées"] / masque.sum() if masque.any() else np.nan
        )
    df["Score équilibré (%)"] = (df["Hausses détectées (%)"] + df["Baisses détectées (%)"]) / 2
    return df

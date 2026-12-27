"""Laboratoire du MLP optimisé B02. PyTorch est importé uniquement sur demande."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .commun import RACINE, VERT, BLEU, fr, lire, tracer
from .comparaison import aligner, RF
from .coefficients import variable_lineaire
from .lineaires import MANIFESTE
from .mlp import OPTUNA, POIDS, REFERENCE, calculer, contributions, reglages

STYLE = """
<style>
.mlp-flow {display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;align-items:stretch;
 gap:clamp(5px,1vw,16px);background:#f6f9fc;color:#17334c;padding:18px;border:1px solid #dce6ee;border-radius:12px}
.mlp-flow section {display:flex;flex-direction:column;justify-content:space-between;align-items:center;
 text-align:center;gap:9px;padding:14px 4px;background:white;border:1px solid #dde6ed;border-radius:10px}
.mlp-flow b{font-size:15px;line-height:1.25}
.mlp-flow small{font-size:12px;line-height:1.4;color:#52697f}
.mlp-flow span{align-self:center;font-size:22px;color:#648197}
.mlp-flow .mlp-points{display:grid;grid-template-columns:repeat(var(--cols),1fr);width:min(84%,124px);
 gap:4px;align-items:center;margin:5px auto}
.mlp-flow i{display:block;aspect-ratio:1;border-radius:50%;background:#dce4ec;max-width:16px;width:100%;margin:auto}
.mlp-flow section:last-child{background:#eaf8f4;border-color:#b0e1d6}
.mlp-flow strong{font-size:clamp(16px,1.55vw,23px);color:#17334c;white-space:nowrap}
@media (max-width:930px){.mlp-flow{grid-template-columns:1fr 1fr}.mlp-flow span{display:none}}
</style>
"""


def exporter(table, label, nom, cle):
    st.download_button(
        label,
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"B02_MLP_{cle.removeprefix('mlp_')}_{nom}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        key="mlp_export_" + cle + nom,
    )


def parametres(cfg):
    p = cfg["params"]
    st.dataframe(
        pd.DataFrame(
            [
                (
                    "hidden_layers",
                    "64 → 32",
                    "Deux couches combinent les entrées pour apprendre des relations non linéaires.",
                ),
                (
                    "learning_rate",
                    fr(p["learning_rate"], 9),
                    "Règle la taille des ajustements effectués par Adam.",
                ),
                (
                    "weight_decay",
                    fr(p["weight_decay"], 9),
                    "Pénalise les grands paramètres du réseau pendant l’entraînement.",
                ),
                (
                    "batch_size",
                    str(p["batch_size"]),
                    "Nombre de séances par mise à jour, sauf pour le dernier lot.",
                ),
                (
                    "seed",
                    str(cfg["seed"]),
                    "Fixe les tirages utilisés pour initialiser les poids et mélanger les lots.",
                ),
                (
                    "final_epochs",
                    str(cfg["final"]),
                    "Nombre de passages sur Train, fixé par la médiane des cinq découpages internes.",
                ),
            ],
            columns=["Paramètre", "Valeur", "Interprétation"],
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Les calculs utilisent les valeurs complètes du manifeste D05. Optuna a déjà sélectionné ces réglages sur Train."
    )


def points(a, noms, cols, entree=False):
    pastilles = []
    for nom, x in zip(noms, a):
        couleur = VERT if x > 0 else (BLEU if entree and x < 0 else "#dce4ec")
        info = escape(f"{nom} · {fr(x,5)}")
        pastilles.append(f'<i style="background:{couleur}" title="{info}"></i>')
    return f'<div class="mlp-points" style="--cols:{cols}">' + "".join(pastilles) + "</div>"


def architecture(e, i):
    u, h1, h2, s = [a[i] for a in e["activations"]]
    p = e["previsions"][i]
    obs = e["base"].Realise.iloc[i]
    noms = [f"Neurone {j+1}" for j in range(64)]
    st.html(STYLE + f"""
    <div class="mlp-flow">
    <section><b>30 entrées</b><small>IWM et SPY</small>{points(u,e["noms"],6,True)}
    <small>Variables standardisées</small></section><span>→</span>
    <section><b>Couche 1 · 64</b><small>Activation ReLU</small>{points(h1,noms,8)}
    <small>{np.count_nonzero(h1)} neurones actifs sur 64</small></section><span>→</span>
    <section><b>Couche 2 · 32</b><small>Activation ReLU</small>{points(h2,noms,8)}
    <small>{np.count_nonzero(h2)} neurones actifs sur 32</small></section><span>→</span>
    <section><b>Sortie · 1</b><small>Prévision pour IWM</small><strong>{fr(100*p,6)} %</strong>
    <small>Observé · {fr(100*obs,4)} %</small></section></div>""")
    st.caption(
        "Survole un point pour lire sa valeur. Vert pour une valeur positive, violet pour une entrée négative et gris pour zéro. La valeur observée sert à l’évaluation."
    )
    st.markdown(
        "**ReLU** garde une somme positive et remplace toute somme négative par zéro. La dernière couche est linéaire, ce qui permet aussi de prévoir une baisse."
    )
    st.markdown(
        f"**Retour au rendement** · Sortie standardisée ({fr(s[0],6)}) × écart-type de Train ({fr(100*e['ecart'],6)} %) + moyenne de Train ({fr(100*e['moyenne'],6)} %) = **{fr(100*p,6)} %**."
    )
    st.caption(
        "Le réseau apprend 4 097 paramètres. Chaque neurone combine les sorties de la couche précédente avec ses poids et ajoute un biais."
    )
    if st.checkbox("Voir les 30 entrées et les activations", key="mlp_detail_" + e["nom"]):
        tab = pd.DataFrame(
            {
                "Variable": e["noms"],
                "Valeur brute": e["brut"][i],
                "Valeur standardisée": u,
                "Interprétation": [variable_lineaire(n) for n in e["noms"]],
            }
        )
        st.dataframe(tab, hide_index=True, width="stretch")
        lignes = [
            (c + 1, j + 1, float(x), float(e["activations"][c + 1][i, j]))
            for c in (0, 1)
            for j, x in enumerate(e["sommes"][c][i])
        ]
        table = pd.DataFrame(lignes, columns=["Couche", "Neurone", "Avant ReLU", "Après ReLU"])
        st.dataframe(table, hide_index=True, width="stretch")
        date = e["base"].Date.iloc[i].strftime("%Y%m%d")
        exporter(
            table,
            "Exporter les 96 activations",
            date,
            "local" if e["pertes"] is not None else "gele",
        )


def neurone(e, i, cle):
    labels = ["Couche 1 · 64 neurones", "Couche 2 · 32 neurones", "Sortie linéaire"]
    a, b = st.columns([2, 1])
    c = labels.index(a.selectbox("Couche", labels, key="couche_" + cle))
    n = len(e["biais"][c])
    j = int(b.number_input("Neurone", 1, n, 1, key=f"unite_{cle}_{c}", disabled=n == 1)) - 1
    t = contributions(e, i, c, j)
    avant = e["sommes"][c][i, j]
    apres = e["activations"][c + 1][i, j]
    st.markdown(
        f"Somme des produits **{fr(t.Produit.sum(),6)}** + biais **({fr(e['biais'][c][j],6)})** = **{fr(avant,6)}**"
    )
    if c < 2:
        st.info(
            f"ReLU conserve les valeurs positives et ramène les autres à zéro. Ce neurone transmet donc {fr(apres,6)} à la couche suivante."
        )
    else:
        st.info(
            f"La sortie linéaire vaut {fr(apres,6)} en unités standardisées. Après conversion, le rendement prévu est de {fr(100*e['previsions'][i],6)} %."
        )
    st.caption(
        "Pour chaque ligne, le produit est la valeur d’entrée multipliée par le poids appris. Les lignes sont triées par valeur absolue du produit. Les nombres affichés sont arrondis."
    )
    st.dataframe(
        t,
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.7f") for k in ["Valeur", "Poids", "Produit"]
        },
    )
    exporter(
        t, "Exporter les produits du neurone", f"{e['base'].Date.iloc[i]:%Y%m%d}_c{c+1}_n{j+1}", cle
    )


def apprentissage(e, cle):
    d = e["pertes"]
    if d is None:
        st.info(
            "Le fichier gelé contient les poids finaux. Choisis « Réentraîner sur Train » pour mesurer la perte de chaque lot."
        )
        return
    st.markdown(
        "**Une époque · 39 mises à jour**  \nLes 1 237 séances de Train sont mélangées, puis réparties en 38 lots de 32 et un dernier lot de 21."
    )
    fig = go.Figure(
        go.Scatter(
            x=d.Lot.tolist(),
            y=d.MSE_standardisee.tolist(),
            customdata=d.Observations.tolist(),
            mode="lines+markers",
            line=dict(color=BLEU, width=2),
            marker=dict(size=6),
            hovertemplate="Lot %{x} · %{customdata} séances<br>MSE %{y:.5f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Lot", tickvals=[1, 5, 10, 15, 20, 25, 30, 35, 39])
    fig.update_yaxes(title="MSE sur cible standardisée", rangemode="tozero")
    tracer(fig, 300)
    st.markdown(
        "Pour chaque lot, la **MSE** est la moyenne des carrés des écarts entre les prévisions et les cibles standardisées. La rétropropagation calcule les gradients. Adam ajuste ensuite les poids et les biais."
    )
    st.caption(
        "Chaque point est mesuré avant la mise à jour du lot. Les lots contiennent des séances différentes. Une hausse ponctuelle de cette courbe ne suffit pas à diagnostiquer un surapprentissage."
    )
    exporter(d, "Exporter les pertes par lot", "pertes", cle)


def arret(cfg):
    st.markdown(
        "**Pourquoi une seule époque ?**  \nDans chacun des cinq découpages chronologiques de Train, le D05 réserve les 15 % les plus récents de la partie d’entraînement pour surveiller la MAE standardisée."
    )
    st.dataframe(
        pd.DataFrame([cfg["epochs"]], columns=[f"Découpage {j}" for j in range(1, 6)]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Chaque case donne le numéro de la meilleure époque, parmi celles parcourues pendant la recherche."
    )
    st.markdown(
        "L’**arrêt anticipé** intervient après 20 époques sans amélioration suffisante (plus de 0,0001), dans une limite de 200 époques. Le D05 restaure les meilleurs poids de ce découpage."
    )
    st.info(
        "La médiane des cinq meilleures époques vaut 1. Le modèle final repart de zéro et parcourt les 1 237 séances de Train une fois, sans arrêt anticipé. La validation 2023–2024 sert ensuite à mesurer ses performances."
    )


def experience_mlp(base, pred, sources, selectionner, train, val):
    with st.container():
        try:
            cfg = reglages((RACINE / MANIFESTE).read_text(encoding="utf-8-sig"), lire(OPTUNA))
        except (OSError, ValueError) as exc:
            st.warning(f"Vérifie le manifeste et le fichier des paramètres du D05. {exc}")
            return
        a, b, c = st.columns([1, 1.25, 1], vertical_alignment="bottom")
        mode = a.selectbox(
            "Mode du MLP", ["Réentraîner sur Train", "Rejouer le modèle gelé"], key="mlp_mode"
        )
        gele = mode.startswith("Rejouer")
        cle = "mlp_gele" if gele else "mlp_local"
        b.markdown("Architecture D05")
        b.markdown("**30 → 64 → 32 → 1 · 4 097 paramètres**")
        lancer = c.button(
            "Rejouer le MLP" if gele else "Entraîner le MLP",
            width="stretch",
            icon=":material/play_arrow:",
            type="primary",
        )
        st.write(
            "Le perceptron multicouche (MLP) combine les 30 variables disponibles à la clôture pour prévoir le rendement d’IWM à la séance suivante."
        )
        st.caption(
            "Lecture des poids du D05 sur CPU, sans entraînement."
            if gele
            else "1 époque sur Train · Lots de 32 · Optimiseur Adam · Essai en mémoire"
        )
        if st.checkbox("Expliquer les hyperparamètres du MLP", key="mlp_aide"):
            parametres(cfg)
        stock = st.session_state.setdefault("mlp_essais", {})
        for k in list(stock):
            if stock[k]["cfg"] != cfg or not stock[k]["base"].equals(base):
                del stock[k]
        if lancer:
            try:
                with st.spinner("Calcul du MLP sur CPU…"):
                    e = calculer(
                        base, lire(train), lire(val), cfg, fichier=RACINE / POIDS if gele else None
                    )
                stock[cle] = e
                selectionner(e["nom"], RF)
            except (
                ImportError,
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                AttributeError,
            ) as exc:
                st.error(f"Calcul interrompu. Vérifie PyTorch et les fichiers du D05. {exc}")
                stock.pop(cle, None)
        for k, essai in stock.items():
            pred[essai["nom"]] = essai["previsions"]
            sources[essai["nom"]] = (
                (POIDS if k == "mlp_gele" else train) + " · " + MANIFESTE + " · " + val
            )
        if cle not in stock:
            return
        e = stock[cle]
        st.success(
            f"{e['nom']} · {'Lecture' if gele else 'Entraînement'} en {fr(e['temps'],3)} s · 501 prévisions de validation"
        )
        ref = pred.get("MLP")
        if (RACINE / REFERENCE).is_file():
            try:
                ref = aligner(base, lire(REFERENCE), {"Predicted_Return": "MLP"})["MLP"]
            except (OSError, ValueError, KeyError) as exc:
                ref = None
                st.warning(f"Contrôle des dates impossible. {exc}")
        if ref is not None:
            ecart = float(np.max(abs(e["previsions"] - ref)))
            if ecart <= 1e-8:
                st.caption(
                    f"Prévisions conformes au D05 sur 501 dates · Écart maximal {format(ecart,'.3g').replace('.',',')} en rendement décimal · Tolérance 10⁻⁸."
                )
            else:
                st.warning(
                    f"Écart maximal avec le D05 de {ecart:.4g} en rendement décimal. Vérifie les versions et les données de ton projet."
                )
        else:
            st.warning("La conformité des prévisions au D05 reste à vérifier.")
        vues = ["Parcours d’une séance", "Calcul d’un neurone", "Perte par lot", "Arrêt anticipé"]
        vue = st.radio(
            "Explorer le MLP", vues, horizontal=True, key="vue_" + cle, label_visibility="collapsed"
        )
        if vue in vues[:2]:
            dates = [f"{a:%d/%m/%Y} → {b:%d/%m/%Y}" for a, b in zip(base.Date, base.Target_Date)]
            choix = st.selectbox("Décision à la clôture → séance prévue", dates, key="date_" + cle)
            i = dates.index(choix)
            if vue == vues[0]:
                architecture(e, i)
            else:
                neurone(e, i, cle)
        elif vue == vues[2]:
            apprentissage(e, cle)
        else:
            arret(cfg)
        if st.button("Retirer ce calcul MLP", key="retirer_" + cle):
            del stock[cle]
            st.rerun()

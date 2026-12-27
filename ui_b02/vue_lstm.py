"""Exploration du LSTM de B02, avec les données et réglages du D05."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .commun import RACINE, VERT, BLEU, fr, cartes, lire
from .comparaison import RF, aligner
from .lineaires import MANIFESTE
from .mlp import OPTUNA
from .lstm import NOM, bilan, calculer, fenetre, memoire, reglages

REFERENCE = "results/ml/optimized/predictions/lstm_optimized_validation_predictions.csv"
OR = "#b96015"


def exporter(d, texte, nom):
    st.download_button(
        texte,
        d.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig"),
        file_name=f"B02_LSTM_{nom}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        key="lstm_export_" + nom,
    )


def afficher_fig(fig, cle, h, carte=False):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=h,
        margin=dict(l=5, r=10, b=6, t=8),
        separators=", ",
        font=dict(family="Arial", size=12, color="#405970"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        hovermode="closest" if carte else "x unified",
    )
    fig.update_xaxes(automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, gridcolor="#e5edf2", zerolinecolor="#acbdca")
    st.plotly_chart(
        fig, width="stretch", theme=None, key="lstm_" + cle, config={"displaylogo": False}
    )


def parametres(cfg):
    p = cfg["params"]
    tab = [
        (
            "sequence_length",
            str(p["sequence_length"]),
            "Nombre de séances lues dans l’ordre, jusqu’à la clôture de décision incluse.",
        ),
        ("hidden_size", str(p["hidden_size"]), "Nombre d’unités de mémoire dans chaque couche."),
        (
            "num_layers",
            str(p["num_layers"]),
            "La seconde couche reçoit les états cachés de la première à chaque séance.",
        ),
        (
            "dropout",
            fr(p["dropout"] * 100) + " %",
            "Probabilité de masquer une activation pendant l’entraînement, entre les couches puis avant la sortie.",
        ),
        ("learning_rate", fr(p["learning_rate"], 10), "Règle le pas de l’optimiseur Adam."),
        (
            "batch_size",
            str(p["batch_size"]),
            "Nombre de fenêtres traitées par mise à jour, sauf pour le dernier lot.",
        ),
        (
            "seed",
            str(cfg["seed"]),
            "Graine des tirages pour les poids, le mélange des fenêtres et le dropout.",
        ),
        (
            "final_epochs",
            str(cfg["final"]),
            "Médiane des meilleures époques sur les cinq découpages de Train.",
        ),
    ]
    st.dataframe(
        pd.DataFrame(tab, columns=["Paramètre", "Valeur", "Interprétation"]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Les réglages complets du D05 sont réutilisés sans relancer Optuna. Le dropout est désactivé pour les prévisions."
    )


def sequence(e, i):
    brut, z = fenetre(e, i)
    ligne = e["base"].iloc[i]
    dates = brut.index.strftime("%d/%m/%Y").tolist()
    st.html(f"""<style>
    .seq-flow{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;color:#16304c}}
    .seq-flow div{{padding:15px 13px;background:#f5f8fb;border:1px solid #dae4ef;border-radius:10px;position:relative}}
    .seq-flow div:last-child{{background:#e9faf5;border-color:#b7e2d8}}
    .seq-flow b{{display:block;font-size:clamp(16px,1.5vw,21px);margin:5px 0;line-height:1.25}}
    .seq-flow small{{font-size:12px;color:#53677f;display:block}}
    .seq-flow div:not(:last-child)::after{{position:absolute;right:-15px;top:40%;width:18px;text-align:center;background:white;z-index:1;content:"→";color:#5f7184}}
    @media(max-width:900px){{.seq-flow{{grid-template-columns:1fr 1fr}}.seq-flow div:nth-child(2)::after{{content:none}}}}
    </style><div class="seq-flow">
    <div><small>Entrée · IWM et SPY</small><b>20 × 30 valeurs</b><small>{dates[0]} → {dates[-1]}</small></div>
    <div><small>LSTM · couche 1</small><b>32 unités</b><small>20 états transmis à la couche 2</small></div>
    <div><small>LSTM · couche 2</small><b>32 unités</b><small>Dernier état transmis à la sortie</small></div>
    <div><small>IWM prévu le {ligne.Target_Date:%d/%m/%Y}</small><b>{fr(e['previsions'][i]*100,6)} %</b><small>Observé · {fr(ligne.Realise*100,4)} %</small></div>
    </div>""")
    st.markdown("**Les 20 séances dans l’ordre de lecture**")
    actifs = st.radio(
        "Variables",
        ["IWM et SPY", "IWM", "SPY"],
        horizontal=True,
        key="lstm_actifs",
        label_visibility="collapsed",
    )
    noms = [n for n in z if actifs == "IWM et SPY" or n.startswith(actifs + "_")]
    noms.sort(key=lambda n: n.split("_")[0])
    fig = go.Figure(
        go.Heatmap(
            z=z[noms].to_numpy().T.tolist(),
            x=dates,
            y=noms,
            customdata=(brut[noms].to_numpy().T * 100).tolist(),
            xgap=1,
            ygap=1,
            colorscale=[[0, BLEU], [0.5, "#f1f5fa"], [1, VERT]],
            zmin=-3,
            zmax=3,
            colorbar=dict(
                title="Écarts-types",
                thickness=11,
                tickvals=[-3, -2, -1, 0, 1, 2, 3],
                ticktext=["≤ −3", "−2", "−1", "0", "1", "2", "≥ 3"],
            ),
            hovertemplate="%{x} · %{y}<br>Valeur brute · %{customdata:.5f} %<br>Standardisée · %{z:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=dates,
        ticktext=[d[:5] for d in dates],
        tickangle=-45,
        side="top",
    )
    fig.update_yaxes(autorange="reversed", tickmode="linear", tickfont=dict(size=11))
    afficher_fig(fig, "fenetre", len(noms) * 16 + 72, True)
    st.caption(
        "Une colonne par séance, une ligne par variable. Survole une case pour lire la valeur brute et la valeur standardisée. Violet sous la moyenne de Train, vert au-dessus. La couleur sature à ±3 écarts-types."
    )
    if brut.index[0].year < 2023:
        st.info(
            "Les séances de 2022 fournissent l’historique déjà connu à la clôture. Le rendement de la séance à prévoir est réservé à l’évaluation."
        )
    st.caption(
        "Le réseau repart de deux états nuls par couche à chaque fenêtre. Les 20 séances restent dans l’ordre même lorsque les fenêtres sont mélangées pendant l’entraînement."
    )
    choix = st.checkbox("Voir les 20 lignes en tableau", key="lstm_table")
    if choix:
        st.dataframe(z[noms].reset_index(), hide_index=True, width="stretch")
    exporter(
        z.reset_index(),
        "Exporter les 20 séances standardisées",
        f"fenetre_{dates[-1].replace('/','')}",
    )


def portes(e, i):
    a, b, c = st.columns([1, 1, 2])
    couche = a.selectbox("Couche LSTM", [1, 2], key="lstm_couche")
    unite = int(b.number_input("Unité de mémoire", 1, 32, 1, key="lstm_cellule"))
    k = c.slider("Étape dans la fenêtre", 1, 20, 20, key="lstm_pas")
    d = memoire(e, i, couche - 1, unite - 1)
    r = d.iloc[k - 1]
    st.markdown(
        f"**Séance du {r.Date:%d/%m/%Y}** · Étape {k} sur 20 · Couche {couche}, unité {unite}"
    )
    cartes(
        ("Porte d’oubli · f", fr(r.Oubli, 4), "Part conservée du passé", BLEU),
        ("Porte d’entrée · i", fr(r.Entree, 4), "Part de la valeur candidate", VERT),
        ("Porte de sortie · o", fr(r.Sortie, 4), "Part transmise de tanh(c)", OR),
    )
    st.markdown(
        f"**Mémoire c** = passé conservé + ajout = ({fr(r.Oubli,4)} × {fr(r.Precedente,4)}) + ({fr(r.Entree,4)} × {fr(r.Candidate,4)}) = **{fr(r.Memoire,5)}**"
    )
    st.markdown(
        f"**État caché h** = porte de sortie × tanh(c) = {fr(r.Sortie,4)} × tanh({fr(r.Memoire,5)}) = **{fr(r.Etat_cache,5)}**"
    )
    st.caption(
        "La valeur candidate propose une mise à jour de la mémoire. La fonction tanh ramène une valeur entre −1 et 1. Les trois portes ont des valeurs entre 0 et 1. Les calculs utilisent les valeurs complètes."
    )
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    for col, nom, couleur, row in [
        ("Oubli", "Oubli", BLEU, 1),
        ("Entree", "Entrée", VERT, 1),
        ("Sortie", "Sortie", OR, 1),
        ("Memoire", "Mémoire c", "#18385b", 2),
        ("Etat_cache", "État caché h", "#ae4479", 2),
    ]:
        fig.add_trace(
            go.Scatter(
                x=d.Etape.tolist(),
                y=d[col].tolist(),
                name=nom,
                mode="lines+markers",
                line=dict(color=couleur, width=2),
                marker=dict(size=5),
                customdata=d.Date.dt.strftime("%d/%m/%Y").tolist(),
                hovertemplate="%{customdata} · " + nom + " · %{y:.5f}<extra></extra>",
            ),
            row=row,
            col=1,
        )
    fig.add_vline(x=k, line_dash="dot", line_color="#697d92", line_width=1.5)
    fig.update_yaxes(title_text="Portes", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="États", row=2, col=1)
    fig.update_xaxes(range=[0.7, 20.3], dtick=1)
    fig.update_xaxes(title_text="Étape dans la fenêtre", row=2, col=1)
    afficher_fig(fig, "portes", 415)
    if couche == 2:
        st.caption(
            "La sortie combine les 32 états cachés de la couche 2 à l’étape 20. Le curseur explore la mémoire et laisse la prévision finale inchangée."
        )
    else:
        st.caption(
            "À chaque étape, les 32 états cachés de cette couche alimentent la couche 2. Les portes décrivent le calcul interne du réseau, pas des probabilités de hausse."
        )
    exporter(
        d,
        "Exporter les 20 étapes de cette unité",
        f"portes_{d.Date.iloc[-1]:%Y%m%d}_c{couche}_u{unite}",
    )


def apprentissage(e):
    d = e["pertes"]
    st.markdown("**2 époques · 40 mises à jour**")
    st.write(
        "Sur 1 237 lignes de Train, les 19 premières n’ont pas encore 20 séances complètes. Chacune des deux époques parcourt 1 218 fenêtres, en 19 lots de 64 puis un dernier lot de 2."
    )
    fig = go.Figure()
    for ep, couleur in [(1, BLEU), (2, VERT)]:
        s = d[d.Epoque == ep]
        fig.add_trace(
            go.Scatter(
                x=s.Lot.tolist(),
                y=s.MSE.tolist(),
                name=f"Époque {ep}",
                mode="lines+markers",
                line=dict(color=couleur, width=2),
                customdata=s.Fenetres.tolist(),
                hovertemplate=f"Époque {ep} · "
                + "%{customdata} fenêtres · MSE %{y:.5f}<extra></extra>",
            )
        )
    fig.update_xaxes(title_text="Lot dans l’époque", dtick=1)
    fig.update_yaxes(title_text="MSE standardisée", rangemode="tozero")
    afficher_fig(fig, "pertes", 315)
    st.caption(
        "Chaque point mesure l’erreur quadratique moyenne avant la mise à jour par Adam. Les fenêtres sont remélangées entre les époques. Le lot 20 est particulièrement sensible aux valeurs extrêmes car il ne contient que deux fenêtres."
    )
    for ep, s in d.groupby("Epoque"):
        st.markdown(
            f"**Époque {ep}** · MSE moyenne pondérée par le nombre de fenêtres · {fr(np.average(s.MSE,weights=s.Fenetres),6)}"
        )
    st.caption(
        "Ces valeurs décrivent l’apprentissage sur Train. À elles seules, elles ne permettent pas de conclure à un surapprentissage."
    )
    exporter(d, "Exporter les pertes du LSTM", "pertes")


def arret(cfg):
    st.markdown("**Pourquoi deux époques ?**")
    st.write(
        "Lors de la recherche Optuna, le D05 utilise cinq découpages chronologiques de Train. Dans chacun, les 15 % les plus récents de la partie d’entraînement servent à surveiller la MAE standardisée."
    )
    st.dataframe(
        pd.DataFrame([cfg["epochs"]], columns=[f"Découpage {j}" for j in range(1, 6)]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Chaque nombre correspond à l’époque des meilleurs poids conservés. La patience est de 20 époques sans amélioration supérieure à 0,0001, dans une limite de 200 époques."
    )
    st.info(
        "Époques classées · "
        + " · ".join(map(str, sorted(cfg["epochs"])))
        + ". La médiane vaut 2. Le LSTM final repart de zéro pour deux passages complets sur les fenêtres de Train."
    )
    st.markdown(
        f"**Dropout de {fr(100*cfg['params']['dropout'])} %** · Pendant l’entraînement, le réseau masque aléatoirement des activations entre ses deux couches et avant la sortie linéaire. Pendant l’évaluation, toutes les activations sont disponibles."
    )
    st.caption(
        "L’application reprend les réglages déjà sélectionnés. Elle ne relance ni la recherche Optuna ni l’arrêt anticipé. Les 501 séances de validation servent à évaluer les prévisions."
    )


def comparaison(base, e, pred):
    d = bilan(base, e, pred)
    st.markdown("**Même calendrier · 501 séances en 2023–2024**")
    st.dataframe(
        d.reset_index(),
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.6f" if k != "Direction (%)" else "%.2f")
            for k in ("MAE", "RMSE", "Direction (%)")
        },
    )
    n = int((base.Realise > 0).sum())
    st.write(
        f"Sur ces séances, IWM a connu {n} hausses et {int((base.Realise<0).sum())} baisses. Le LSTM a prévu {int(d.loc[NOM,'Hausses prévues'])} hausses."
    )
    st.caption(
        "Les lignes MLP et Random Forest reprennent les références enregistrées. Deux modèles peuvent trouver le même nombre de directions correctes et prévoir des hausses à des fréquences très différentes."
    )
    exporter(d.reset_index(), "Exporter le comparatif LSTM", "comparaison")


def experience_lstm(base, pred, sources, selectionner, train, val):
    with st.container():
        try:
            cfg = reglages((RACINE / MANIFESTE).read_text(encoding="utf-8-sig"), lire(OPTUNA))
        except (OSError, ValueError) as exc:
            st.warning(str(exc))
            return
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        a.markdown("**LSTM · 20 séances × 30 variables · 2 couches de 32 unités**")
        a.caption("Réglages D05 · 16 673 paramètres · 2 époques · CPU")
        lancer = b.button(
            "Entraîner le LSTM", icon=":material/play_arrow:", type="primary", width="stretch"
        )
        st.write(
            "Le LSTM lit les séances de la plus ancienne à la plus récente. Sa mémoire évolue à chaque étape pour prévoir le rendement d’IWM à la séance suivante."
        )
        if st.checkbox("Expliquer les hyperparamètres du LSTM", key="lstm_aide"):
            parametres(cfg)
        cle = "essai_lstm"
        e = st.session_state.get(cle)
        if e is not None and (e["cfg"] != cfg or not e["base"].equals(base)):
            st.session_state.pop(cle)
            e = None
        if lancer:
            try:
                with st.spinner("Construction des fenêtres et entraînement du LSTM sur CPU…"):
                    e = calculer(base, lire(train), lire(val), cfg)
                st.session_state[cle] = e
                selectionner(NOM, "MLP" if "MLP" in pred else RF)
            except (
                ImportError,
                OSError,
                KeyError,
                ValueError,
                RuntimeError,
                AttributeError,
            ) as exc:
                st.error(
                    f"Calcul LSTM interrompu. Vérifie les modules du D05 et les fichiers de données. {exc}"
                )
                st.session_state.pop(cle, None)
                return
        if e is None:
            return
        pred[NOM] = e["previsions"]
        sources[NOM] = (
            "Séquences D05 · data/processed/econometric_splits/ · "
            + train
            + " · "
            + val
            + " · "
            + MANIFESTE
        )
        st.success(
            f"LSTM · essai local · {fr(e['n'],0)} fenêtres Train · {fr(e['temps'],3)} s · 501 prévisions"
        )
        ref = pred.get("LSTM")
        if (RACINE / REFERENCE).is_file():
            try:
                ref = aligner(base, lire(REFERENCE), {"Predicted_Return": "LSTM"})["LSTM"]
            except (KeyError, OSError, ValueError) as exc:
                ref = None
                st.warning(f"Référence D05 non vérifiée. {exc}")
        if ref is None:
            st.warning("Aucune série LSTM de référence vérifiable.")
        else:
            delta = np.max(abs(ref - e["previsions"]))
            texte = f"Écart maximal {delta:.3g} en rendement décimal".replace(".", ",")
            if delta <= 1e-8:
                st.caption(
                    "Prévisions conformes au D05 sur 501 dates · " + texte + " · Tolérance 10⁻⁸"
                )
            else:
                st.warning(
                    "Les prévisions locales s’écartent du D05. "
                    + texte
                    + ". Vérifie les versions et les données."
                )
        vues = [
            "Fenêtre de 20 séances",
            "Mémoire et portes",
            "Perte par lot",
            "Arrêt anticipé",
            "Comparaison",
        ]
        vue = st.radio(
            "Explorer le LSTM", vues, horizontal=True, key="vue_lstm", label_visibility="collapsed"
        )
        if vue in vues[:2]:
            dates = [f"{a:%d/%m/%Y} → {b:%d/%m/%Y}" for a, b in zip(base.Date, base.Target_Date)]
            i = dates.index(
                st.selectbox("Décision à la clôture → séance prévue", dates, key="date_lstm")
            )
            if vue == vues[0]:
                sequence(e, i)
            else:
                portes(e, i)
        elif vue == vues[2]:
            apprentissage(e)
        elif vue == vues[3]:
            arret(cfg)
        else:
            comparaison(base, e, pred)
        if st.button("Retirer l’essai LSTM", key="retirer_lstm"):
            del st.session_state[cle]
            st.rerun()

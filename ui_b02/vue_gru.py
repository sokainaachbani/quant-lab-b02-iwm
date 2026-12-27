"""Exploration du GRU de B02, avec les données et réglages du D05."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .commun import RACINE, VERT, BLEU, fr, cartes, lire
from .comparaison import RF, aligner
from .lineaires import MANIFESTE
from .mlp import OPTUNA
from .gru import NOM, bilan, calculer, fenetre, memoire, reglages

REFERENCE = "results/ml/optimized/predictions/gru_optimized_validation_predictions.csv"
OR = "#b96015"


def exporter(d, texte, nom):
    st.download_button(
        texte,
        d.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig"),
        file_name=f"B02_GRU_{nom}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        key="gru_export_" + nom,
    )


def afficher_fig(fig, cle, h, carte=False):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=h,
        margin=dict(l=5, r=10, b=6, t=32 if cle == "pertes" else 8),
        separators=", ",
        font=dict(family="Arial", size=12, color="#405970"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        hovermode="closest" if carte else "x unified",
    )
    fig.update_xaxes(automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, gridcolor="#e5edf2", zerolinecolor="#acbdca")
    st.plotly_chart(
        fig, width="stretch", theme=None, key="gru_" + cle, config={"displaylogo": False}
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
    <div><small>Entrée · IWM et SPY</small><b>30 × 30 valeurs</b><small>{dates[0]} → {dates[-1]}</small></div>
    <div><small>GRU · couche 1</small><b>32 unités</b><small>30 états transmis à la couche 2</small></div>
    <div><small>GRU · couche 2</small><b>32 unités</b><small>Dernier état transmis à la sortie</small></div>
    <div><small>IWM prévu le {ligne.Target_Date:%d/%m/%Y}</small><b>{fr(e['previsions'][i]*100,6)} %</b><small>Observé · {fr(ligne.Realise*100,4)} %</small></div>
    </div>""")
    st.markdown("**Les 30 séances dans l’ordre de lecture**")
    st.caption(
        "Le GRU du D05 lit 10 séances de plus que le LSTM. Les deux prévoient une seule séance en avance."
    )
    actifs = st.radio(
        "Variables",
        ["IWM et SPY", "IWM", "SPY"],
        horizontal=True,
        key="gru_actifs",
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
        "Le réseau repart d’un état nul par couche à chaque fenêtre. Les 30 séances restent dans l’ordre même lorsque les fenêtres sont mélangées pendant l’entraînement."
    )
    choix = st.checkbox("Voir les 30 lignes en tableau", key="gru_table")
    if choix:
        st.dataframe(z[noms].reset_index(), hide_index=True, width="stretch")
    exporter(
        z.reset_index(),
        "Exporter les 30 séances standardisées",
        f"fenetre_{dates[-1].replace('/','')}",
    )


def portes(e, i):
    a, b, c = st.columns([1, 1, 2])
    couche = a.selectbox("Couche GRU", [1, 2], key="gru_couche")
    unite = int(b.number_input("Unité de mémoire", 1, 32, 1, key="gru_cellule"))
    k = c.slider("Étape dans la fenêtre", 1, 30, 30, key="gru_pas")
    d = memoire(e, i, couche - 1, unite - 1)
    r = d.iloc[k - 1]
    st.markdown(
        f"**Séance du {r.Date:%d/%m/%Y}** · Étape {k} sur 30 · Couche {couche}, unité {unite}"
    )
    cartes(
        ("Réinitialisation · r", fr(r.Reset, 4), "Poids du passé dans la candidate", BLEU),
        ("Mise à jour · z", fr(r.Update, 4), "Part de l’état précédent conservée", VERT),
        ("Nouvelle information · 1 − z", fr(1 - r.Update, 4), "Poids de la candidate", OR),
        ("État caché · h", fr(r.Etat_cache, 5), "Valeur transmise à cette étape"),
    )
    st.markdown(
        f"**1. Valeur candidate** · tanh({fr(r.Entree_proj,5)} + {fr(r.Reset,4)} × ({fr(r.Passe_proj,5)})) ≈ **{fr(r.Candidate,5)}**"
    )
    st.markdown(
        f"**2. État caché** · {fr(r.Update,4)} × ({fr(r.Precedent,5)}) + {fr(1-r.Update,4)} × ({fr(r.Candidate,5)}) ≈ **{fr(r.Etat_cache,5)}**"
    )
    st.caption(
        "La porte r pondère la contribution récurrente après multiplication par les poids et ajout du biais. La porte z répartit le poids entre l’ancien état et la candidate. Les calculs utilisent les valeurs complètes."
    )
    if k == 1:
        st.info(
            "Au départ, l’état précédent est nul. La contribution récurrente à la candidate peut néanmoins inclure un biais appris."
        )
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    for col, nom, couleur, row in [
        ("Reset", "Réinitialisation r", BLEU, 1),
        ("Update", "Mise à jour z", VERT, 1),
        ("Candidate", "Candidate", OR, 2),
        ("Etat_cache", "État caché h", "#18385b", 2),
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
    fig.update_xaxes(range=[0.7, 30.3], dtick=1)
    fig.update_xaxes(title_text="Étape dans la fenêtre", row=2, col=1)
    afficher_fig(fig, "portes", 415)
    if couche == 2:
        st.caption(
            "La sortie combine les 32 états cachés de la couche 2 à l’étape 30. Le curseur permet de suivre le calcul sans changer la prévision finale."
        )
    else:
        st.caption(
            "À chaque étape, les 32 états cachés de cette couche alimentent la couche 2. Les portes décrivent le calcul interne du réseau, pas des probabilités de hausse."
        )
    exporter(
        d,
        "Exporter les 30 étapes de cette unité",
        f"portes_{d.Date.iloc[-1]:%Y%m%d}_c{couche}_u{unite}",
    )


def apprentissage(e):
    d = e["pertes"]
    st.markdown("**8 époques · 80 mises à jour**")
    st.write(
        "Les 1 237 lignes de Train donnent 1 208 fenêtres de 30 séances. Chaque époque parcourt 9 lots de 128 fenêtres et un dernier lot de 56."
    )
    moy = [np.average(s.MSE, weights=s.Fenetres) for _, s in d.groupby("Epoque")]
    ep = st.slider("Époque à examiner", 1, len(moy), len(moy), key="gru_epoque")
    s = d[d.Epoque == ep]
    cartes(
        ("MSE à l’époque 1", fr(moy[0], 6), "Moyenne pondérée", BLEU),
        (f"MSE à l’époque {ep}", fr(moy[ep - 1], 6), "Moyenne pondérée", VERT),
        ("Dernier lot", fr(s.MSE.iloc[-1], 6), f"Époque {ep} · 56 fenêtres"),
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=["MSE moyenne par époque", f"MSE des 10 lots de l’époque {ep}"],
    )
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(moy) + 1)),
            y=moy,
            mode="lines+markers",
            line_color=BLEU,
            marker=dict(
                size=[11 if i == ep else 6 for i in range(1, len(moy) + 1)],
                color=[VERT if i == ep else BLEU for i in range(1, len(moy) + 1)],
            ),
            hovertemplate="Époque %{x} · %{y:.6f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=s.Lot.tolist(),
            y=s.MSE.tolist(),
            marker_color=VERT,
            customdata=s.Fenetres.tolist(),
            hovertemplate="Lot %{x} · %{customdata} fenêtres · %{y:.5f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(showlegend=False)
    fig.update_annotations(font_size=13)
    fig.update_xaxes(title_text="Époque", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Lot", dtick=1, row=1, col=2)
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    afficher_fig(fig, "pertes", 315)
    st.caption(
        "Les échelles verticales diffèrent. Chaque perte mesure la MSE sur les cibles standardisées avant la mise à jour par Adam. Le dernier lot pèse 56 fenêtres dans la moyenne. Les lots sont remélangés à chaque époque."
    )
    st.caption("Ces variations sur Train ne suffisent pas à diagnostiquer un surapprentissage.")
    exporter(d, "Exporter les pertes du GRU", "pertes")


def arret(cfg):
    st.markdown("**Pourquoi huit époques ?**")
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
        + ". La médiane vaut 8. Le GRU final repart de zéro pour huit passages complets sur les fenêtres de Train."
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
    mesures = ["MAE", "RMSE", "Direction (%)", "Sens correct", "Hausses prévues", "Baisses prévues"]
    st.dataframe(
        d[mesures].reset_index(),
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.6f" if k != "Direction (%)" else "%.2f")
            for k in mesures[:3]
        },
    )
    plus = int((base.Realise > 0).sum())
    moins = int((base.Realise < 0).sum())
    st.markdown(
        f"**Directions réellement détectées** · {plus} hausses et {moins} baisses observées"
    )
    fig = go.Figure()
    for nom, total, teinte in [("Hausses", plus, VERT), ("Baisses", moins, BLEU)]:
        fig.add_trace(
            go.Bar(
                orientation="h",
                name=nom + " détectées",
                y=d.index.tolist(),
                x=d[nom + " détectées (%)"].tolist(),
                marker_color=teinte,
                customdata=d[nom + " trouvées"].tolist(),
                text=[f"{n} / {total}" for n in d[nom + " trouvées"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y} · "
                + nom
                + " · %{customdata} / "
                + str(total)
                + " · %{x:.2f} %<extra></extra>",
            )
        )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 112], ticksuffix=" %", dtick=20)
    fig.update_layout(barmode="group", bargap=0.24)
    afficher_fig(fig, "directions", 320, True)
    if "LSTM" in d.index:
        st.write(
            f"Le GRU reconnaît {int(d.loc[NOM,'Baisses trouvées'])} baisses sur {moins}, contre {int(d.loc['LSTM','Baisses trouvées'])} pour le LSTM. Sur les {plus} hausses, ils en reconnaissent respectivement {int(d.loc[NOM,'Hausses trouvées'])} et {int(d.loc['LSTM','Hausses trouvées'])}."
        )
    st.caption(
        "Le score équilibré donne le même poids au taux de détection des hausses et à celui des baisses. Les autres modèles utilisent leurs prévisions D05 enregistrées."
    )
    st.dataframe(
        d[["Hausses détectées (%)", "Baisses détectées (%)", "Score équilibré (%)"]]
        .round(2)
        .reset_index(),
        hide_index=True,
        width="stretch",
    )
    exporter(d.reset_index(), "Exporter le comparatif GRU", "comparaison")


def experience_gru(base, pred, sources, selectionner, train, val):
    with st.container():
        try:
            cfg = reglages((RACINE / MANIFESTE).read_text(encoding="utf-8-sig"), lire(OPTUNA))
        except (OSError, ValueError) as exc:
            st.warning(str(exc))
            return
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        a.markdown("**GRU · 30 séances × 30 variables · 2 couches de 32 unités**")
        a.caption("Réglages D05 · 12 513 paramètres · 8 époques · CPU")
        lancer = b.button(
            "Entraîner le GRU", icon=":material/play_arrow:", type="primary", width="stretch"
        )
        st.write(
            "Le GRU lit les séances de la plus ancienne à la plus récente. Deux portes modulent un seul état caché par unité. Le LSTM a aussi une mémoire séparée."
        )
        if st.checkbox("Expliquer les hyperparamètres du GRU", key="gru_aide"):
            parametres(cfg)
        cle = "essai_gru"
        e = st.session_state.get(cle)
        if e is not None and (e["cfg"] != cfg or not e["base"].equals(base)):
            st.session_state.pop(cle)
            e = None
        if lancer:
            try:
                with st.spinner("Construction des fenêtres et entraînement du GRU sur CPU…"):
                    e = calculer(base, lire(train), lire(val), cfg)
                st.session_state[cle] = e
                selectionner(NOM, "LSTM" if "LSTM" in pred else RF)
            except (
                ImportError,
                OSError,
                KeyError,
                ValueError,
                RuntimeError,
                AttributeError,
            ) as exc:
                st.error(
                    f"Calcul GRU interrompu. Vérifie les modules du D05 et les fichiers de données. {exc}"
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
            f"GRU · essai local · {fr(e['n'],0)} fenêtres Train · {fr(e['temps'],3)} s · 501 prévisions"
        )
        ref = pred.get("GRU")
        if (RACINE / REFERENCE).is_file():
            try:
                ref = aligner(base, lire(REFERENCE), {"Predicted_Return": "GRU"})["GRU"]
            except (KeyError, OSError, ValueError) as exc:
                ref = None
                st.warning(f"Référence D05 non vérifiée. {exc}")
        if ref is None:
            st.warning("Aucune série GRU de référence vérifiable.")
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
            "Fenêtre de 30 séances",
            "Portes et état caché",
            "Perte par lot",
            "Arrêt anticipé",
            "Comparaison",
        ]
        vue = st.radio(
            "Explorer le GRU", vues, horizontal=True, key="vue_gru", label_visibility="collapsed"
        )
        if vue in vues[:2]:
            dates = [f"{a:%d/%m/%Y} → {b:%d/%m/%Y}" for a, b in zip(base.Date, base.Target_Date)]
            i = dates.index(
                st.selectbox("Décision à la clôture → séance prévue", dates, key="date_gru")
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
        if st.button("Retirer l’essai GRU", key="retirer_gru"):
            del st.session_state[cle]
            st.rerun()

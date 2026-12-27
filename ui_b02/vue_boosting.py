"""Exploration interactive des régressions additives du D05."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .boosting import CODES, TOLERANCE, configuration, entrainer_boosting, progression
from .commun import RACINE, BLEU, VERT, ROUGE, cartes, fr, lire
from .diagnostic_boosting import diagnostiquer
from .comparaison import ML, RF
from .lineaires import MANIFESTE
from .vue_arbres import importance

AIDE = {
    "n_estimators": "Nombre de corrections successives, avec un arbre à chaque étape.",
    "max_depth": "Nombre maximal de décisions successives dans un arbre.",
    "learning_rate": "Facteur appliqué à la contribution de chaque nouvel arbre.",
    "subsample": "Fraction des observations de Train tirée pour chaque arbre.",
    "min_samples_leaf": "Nombre minimal d’observations par feuille.",
    "min_child_weight": "Poids minimal dans chaque enfant, calculé à partir des dérivées secondes de la perte.",
    "colsample_bytree": "Fraction des variables candidates tirée pour chaque arbre.",
    "reg_lambda": "Pénalité L2 sur les poids des feuilles de XGBoost.",
    "random_state": "Graine des tirages aléatoires lors de l’entraînement.",
}


def reglages(p):
    lignes = []
    for k, x in p.items():
        if k in ("subsample", "colsample_bytree"):
            valeur = fr(x * 100) + " %"
        else:
            valeur = f"{x:.8g}".replace(".", ",")
        lignes.append({"Paramètre": k, "Valeur": valeur, "Interprétation": AIDE[k]})
    st.dataframe(lignes, hide_index=True, width="stretch")
    st.caption(
        "L’affichage arrondit les valeurs. L’entraînement utilise la précision du manifeste, sans relancer Optuna."
    )


def graphique(fig, cle, hauteur):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=5, r=15, t=20, b=6),
        height=hauteur,
        font=dict(family="Arial", size=12, color="#405970"),
        separators=", ",
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_yaxes(automargin=True, gridcolor="#e5edf2", zerolinecolor="#acbdca")
    fig.update_xaxes(showgrid=False, automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=cle, config={"displaylogo": False})


def exporter_detail(df, libelle, nom):
    st.download_button(
        libelle,
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name=nom,
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        key="export_" + nom,
    )


def explorer(e, cle):
    base = e["base"]
    n = len(e["courbe"]) - 1
    a, b = st.columns([1, 1.25])
    dates = [f"{d:%d/%m/%Y} → {t:%d/%m/%Y}" for d, t in zip(base.Date, base.Target_Date)]
    choix = a.selectbox("Décision → séance prévue", dates, key="seance_" + cle)
    ligne = dates.index(choix)
    k = b.slider("Arbre à examiner", 1, n, 1, key="etape_" + cle)
    df = progression(e, ligne)
    prev = df.Prevision.to_numpy() * 100
    delta = df.Correction.to_numpy() * 100

    def signe(v):
        return ("+" if v > 0 else "") + fr(v, 6)

    st.html(f"""<style>
    .bo-eq{{display:flex;align-items:center;gap:12px;background:#f3f7fa;padding:14px 16px;border-radius:12px;flex-wrap:wrap;color:#203851}}
    .bo-eq div{{flex:1 1 130px}}.bo-eq small{{display:block;font-size:12px;color:#526981}}
    .bo-eq strong{{font-size:clamp(15px,1.35vw,20px);font-variant-numeric:tabular-nums;white-space:nowrap}}
    .bo-eq b{{font-size:18px;color:#758b9c}}.bo-eq div:last-child strong{{color:#067a6c}}
    </style>
    <div class="bo-eq">
    <div><small>{'Prévision initiale' if k==1 else f'Après {k-1} arbres'}</small><strong>{fr(prev[k-1],6)} %</strong></div>
    <b>+</b><div><small>Correction de l’arbre {k}</small><strong>({signe(delta[k])} pt)</strong></div>
    <b>=</b><div><small>Prévision à l’étape {k}</small><strong>{fr(prev[k],6)} %</strong></div>
    <div><small>Après les {n} arbres</small><strong>{fr(prev[n],6)} %</strong></div></div>""")
    st.caption(
        "La correction est exprimée en points de pourcentage, taux d’apprentissage inclus. Le curseur explique une étape. Les scores en bas de page restent ceux du modèle complet."
    )
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.11, row_heights=[0.68, 0.32]
    )
    fig.add_trace(
        go.Scatter(
            x=df.Arbres.tolist(),
            y=prev.tolist(),
            mode="lines",
            name="Prévision",
            line=dict(width=2.3, color=VERT),
            hovertemplate="Prévision · %{y:.6f} %<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df.Arbres.tolist()[1:],
            y=delta[1:].tolist(),
            name="Correction",
            marker_color=[VERT if x >= 0 else ROUGE for x in delta[1:]],
            hovertemplate="Correction · %{y:+.6f} pt<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_vline(x=k, line_dash="dot", line_color=BLEU, line_width=1.5)
    fig.add_trace(
        go.Scatter(
            x=[k],
            y=[prev[k]],
            mode="markers",
            marker=dict(color=BLEU, size=10, line=dict(width=1, color="white")),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Prévision (%)", tickformat=".4f", row=1, col=1)
    fig.update_yaxes(title_text="Correction (pt)", tickformat=".4f", row=2, col=1)
    fig.update_xaxes(title_text="Nombre d’arbres", row=2, col=1)
    graphique(fig, "trajet_" + cle, 375)
    st.caption(
        f"Le rendement réalisé du {base.Target_Date.iloc[ligne]:%d/%m/%Y} est de {fr(100*base.Realise.iloc[ligne],4)} %. Il sert à l’évaluation. Les corrections ont été apprises sur Train."
    )
    exporter_detail(
        df, "Exporter les étapes de cette séance", f"B02_{cle}_{base.Date.iloc[ligne]:%Y%m%d}.csv"
    )


def libelle_etape(k):
    if k == 0:
        return "Étape 0 · moyenne de Train"
    return f"Après {k} arbre" + ("s" if k > 1 else "")


def figure_erreurs(d, met, bilan):
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.13,
        subplot_titles=("Train · 1 237 observations", "Validation · 501 prévisions"),
    )
    k = bilan.etape
    for col, (partie, couleur) in enumerate([("Train", BLEU), ("Validation", VERT)], 1):
        y = d[met + "_" + partie]
        fig.add_trace(
            go.Scatter(
                x=d.Arbres.tolist(),
                y=y.tolist(),
                name=partie,
                line=dict(color=couleur, width=2),
                hovertemplate=met + " · %{y:.8f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        # Même abscisse sur les deux panneaux pour comparer les erreurs au même instant.
        fig.add_vline(x=k, line_dash="dot", line_width=1.6, line_color="#a95d13", row=1, col=col)
        fig.add_trace(
            go.Scatter(
                x=[k],
                y=[float(y.iloc[k])],
                mode="markers",
                hoverinfo="skip",
                marker=dict(size=11, color="#b9610a", line=dict(width=1.8, color="white")),
                name="Repère de validation",
            ),
            row=1,
            col=col,
        )
        marge = max(bilan.total * 0.025, 0.5)
        fig.update_xaxes(title_text="Arbres", range=[-marge, bilan.total + marge], row=1, col=col)
        fig.update_yaxes(tickformat=".7f", nticks=5, row=1, col=col)
    fig.update_annotations(font_size=13)
    fig.add_annotation(
        x=k,
        y=0.96,
        yref="y domain",
        row=1,
        col=2,
        text=f"<b>Min. · étape {k}</b>",
        xanchor="left" if k <= bilan.total / 2 else "right",
        xshift=8 if k <= bilan.total / 2 else -8,
        yanchor="top",
        showarrow=False,
        bgcolor="#fff5e6",
        borderpad=4,
        font=dict(size=12, color="#894506"),
    )
    return fig


def evolution(e, cle):
    met = st.radio("Mesure", ["MAE", "RMSE"], horizontal=True, key="mesure_" + cle)
    d = e["courbe"]
    bilan = diagnostiquer(d, met)
    variation = bilan.hausse_relative
    relatif = (
        "Non défini"
        if variation is None
        else ("+" if variation > 0 else "") + fr(variation, 3) + " %"
    )
    cartes(
        (met + " de validation au départ", fr(bilan.debut, 8), libelle_etape(0)),
        ("Minimum en validation", fr(bilan.minimum, 8), libelle_etape(bilan.etape), VERT),
        (met + " de validation finale", fr(bilan.fin, 8), libelle_etape(bilan.total)),
        (
            "Écart relatif au minimum",
            relatif,
            "Minimum nul" if variation is None else "Hausse de l’erreur finale",
            "#944f0c" if bilan.fin > bilan.minimum else VERT,
        ),
    )
    st.caption(
        "Les deux repères orange indiquent la même étape, celle du minimum de validation. "
        "Les erreurs sont en rendement décimal. Les axes verticaux ont des échelles différentes."
    )
    graphique(figure_erreurs(d, met, bilan), "evolution_" + cle, 300)
    st.info(bilan.message)
    st.markdown(
        f"**Train** · {met} de {fr(d[met + '_Train'].iloc[0],8)} au départ "
        f"à {fr(bilan.train_fin,8)} après {bilan.total} arbres."
    )
    st.caption(
        "L’étape 0 correspond à la moyenne des cibles de Train. En cas d’égalité, le premier minimum est affiché. "
        "Ce repère décrit la validation. Le nombre d’arbres et les scores du modèle complet restent inchangés."
    )
    exporter_detail(d, "Exporter les erreurs par étape", f"B02_{cle}_erreurs.csv")


def experience_boosting(base, pred, sources, selectionner, train, val, *, modele):
    with st.container():
        a, b, c = st.columns([1.05, 1.15, 1.15], vertical_alignment="bottom")
        code = next(c for c in CODES if ML[c] == modele)
        a.markdown("Variables")
        a.markdown("**30 · IWM et SPY**")
        nom = ML[code]
        stock = st.session_state.setdefault("essais_boost", {})
        for cle, e in list(stock.items()):
            if not e["base"].equals(base):
                del stock[cle]
        try:
            contenu = (RACINE / MANIFESTE).read_text(encoding="utf-8-sig")
            params = configuration(contenu, code)
        except (OSError, ValueError) as exc:
            st.warning(f"Vérifie {MANIFESTE}. {exc}")
            return
        gele = False
        if code == "xgboost":
            mode = b.selectbox(
                "Mode", ["Réentraîner sur Train", "Rejouer le modèle gelé"], key="mode_xgb"
            )
            gele = mode.startswith("Rejouer")
        else:
            b.markdown("Réglages D05")
            b.markdown(
                f"**{params['n_estimators']} arbres · profondeur max. {params['max_depth']}**"
            )
        cle = code + ("_gele" if gele else "_local")
        lancer = c.button(
            "Rejouer XGBoost" if gele else f"Entraîner {nom}",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )
        st.write(
            "Chaque arbre ajoute une correction à la prévision précédente. Random Forest fait la moyenne des prévisions de ses arbres."
        )
        if gele:
            st.caption(
                "Lecture seule du modèle XGBoost D05 au format natif. L’application reconstitue les étapes sans ajuster les arbres."
            )
        elif code == "xgboost":
            st.caption(
                "Cet essai réutilise le code D05. Les résultats peuvent varier selon l’environnement. Le mode « Rejouer le modèle gelé » permet de retrouver la référence."
            )
        st.caption(
            f"{params['n_estimators']} arbres · taux d’apprentissage {fr(params['learning_rate'],7)} · Réglages D05."
        )
        if st.checkbox("Expliquer les hyperparamètres", key="params_" + code):
            reglages(params)
        if lancer:
            try:
                with st.spinner("Calcul des prévisions à chaque étape…"):
                    e = entrainer_boosting(base, lire(train), lire(val), code, contenu, gele=gele)
                stock[cle] = e
                selectionner(e["nom"], RF)
            except (
                ImportError,
                OSError,
                KeyError,
                ValueError,
                ArithmeticError,
                RuntimeError,
            ) as exc:
                st.error(f"Calcul interrompu pour {nom}. {exc}")
        for k, e in stock.items():
            pred[e["nom"]] = e["previsions"]
            sources[e["nom"]] = (
                "Référence XGBoost · ui_b02/references/xgboost_b02.ubj"
                if e["gele"]
                else f"Essai sur {train} · {MANIFESTE}"
            ) + f" · {val}"
        if cle not in stock:
            return
        e = stock[cle]
        if params != e["params"]:
            st.info("Le manifeste a changé depuis le dernier calcul. Relance le modèle.")
        action = "Lecture" if gele else "Entraînement"
        st.success(
            f"{e['nom']} · {action} en {fr(e['temps'],3)} s · {len(base)} prévisions de validation"
        )
        if nom in pred:
            diff = float(np.max(np.abs(e["previsions"] - pred[nom])))
            if diff <= TOLERANCE:
                st.caption(
                    f"Prévisions conformes au D05 sur {len(base)} dates · Écart maximal {diff:.3g} en rendement décimal."
                )
            else:
                suite = (
                    " Choisis « Rejouer le modèle gelé » pour explorer la référence du D05."
                    if code == "xgboost" and not gele
                    else " Vérifie le manifeste et les fichiers de données."
                )
                st.warning(
                    f"Écart maximal avec le D05 · {fr(diff*100,6)} point de pourcentage. Les graphiques décrivent le calcul affiché."
                    + suite
                )
        else:
            st.warning(
                "Série de référence absente. La correspondance avec le D05 reste à vérifier."
            )
        choix = st.radio(
            "Explorer le boosting",
            ["Corrections successives", "Évolution de l’erreur", "Importance des variables"],
            horizontal=True,
            label_visibility="collapsed",
            key="vue_" + cle,
        )
        if choix == "Corrections successives":
            explorer(e, cle)
        elif choix == "Évolution de l’erreur":
            evolution(e, cle)
        else:
            info = (
                "Gain moyen des séparations utilisant chaque variable, normalisé sur les 30 variables."
                if code == "xgboost"
                else "Réduction relative de l’erreur quadratique apportée par les séparations des arbres sur Train."
            )
            importance(dict(e, code=cle), "Vert · IWM　 Violet · SPY. " + info)
        if st.button("Retirer ce calcul", key="retirer_" + cle):
            del stock[cle]
            st.rerun()

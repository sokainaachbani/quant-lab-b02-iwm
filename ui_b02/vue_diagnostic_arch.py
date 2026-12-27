"""Vues pédagogiques du diagnostic d’hétéroscédasticité conditionnelle."""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .commun import MARCHE, RISQUE, VERT, BLEU, ROUGE, lire, cartes, fr, exporter, tracer
from .volatilite import synthese
from .diagnostic_arch import (
    SERIES,
    RETARDS,
    SEUILS,
    apprentissage,
    validation,
    serie,
    correlogramme,
    diagnostics,
    regroupement,
)

TRAIN = "Train · 2018–2022"
VAL = "Validation · 2023–2024"
VUES = ("Regroupements", "Autocorrélations", "Test ARCH-LM")


def jour(date):
    return date.strftime("%d/%m/%Y")


def proba(p):
    return f"{p:.3e}".replace(".", ",") if p < 0.0001 else fr(p, 4)


def chocs(u, periode):
    t, i, j = regroupement(u)
    z = t.iloc[i : j + 1]
    a, b = st.columns([2, 1], vertical_alignment="center")
    a.subheader("Quand les grands mouvements se suivent")
    zoom = b.checkbox("Zoom sur les 20 séances en surbrillance")
    q = t.iloc[max(0, i - 12) : j + 13] if zoom else t
    st.markdown(
        f"Du **{jour(t.Date[i])}** au **{jour(t.Date[j])}**, la moyenne des rendements au carré atteint son maximum sur 20 séances de cette période. **{int((z.Rendement.abs()>=0.02).sum())} mouvements sur 20** atteignent au moins 2 % en valeur absolue."
    )
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig.add_trace(
        go.Bar(
            x=q.Date,
            y=q.Rendement * 100,
            marker=dict(color=np.where(q.Rendement >= 0, VERT, ROUGE).tolist(), line_width=0),
            name="Rendement",
            hovertemplate="Rendement %{y:.3f} %<extra></extra>",
        ),
        1,
        1,
    )
    fig.add_trace(
        go.Bar(
            x=q.Date,
            y=q.Carre * 10000,
            marker=dict(color=BLEU, line_width=0),
            name="Carré",
            hovertemplate="Carré %{y:.3f} pts²<extra></extra>",
        ),
        2,
        1,
    )
    fig.add_trace(
        go.Scatter(
            x=q.Date,
            y=q.Moyenne_carres_20 * 10000,
            mode="lines",
            line=dict(color="#B56418", width=2.2),
            name="Moyenne sur 20 séances",
            hovertemplate="Moyenne %{y:.3f} pts²<extra></extra>",
        ),
        2,
        1,
    )
    fig.add_vrect(
        x0=t.Date[i].to_pydatetime(),
        x1=t.Date[j].to_pydatetime(),
        line_width=0,
        fillcolor="#EFAE44",
        opacity=0.19,
        layer="below",
    )
    fig.update_layout(bargap=0.08, showlegend=False)
    fig.update_yaxes(title_text="Rendement", ticksuffix=" %", row=1, col=1)
    fig.update_yaxes(title_text="Carré (pts²)", rangemode="tozero", row=2, col=1)
    if zoom:
        fig.update_xaxes(
            tickmode="array",
            tickvals=q.Date.iloc[::6].tolist(),
            ticktext=q.Date.dt.strftime("%d/%m").iloc[::6].tolist(),
            rangebreaks=[dict(bounds=["sat", "mon"])],
        )
    tracer(fig, 420)
    st.caption(
        "En violet, les rendements en points de pourcentage élevés au carré. En orange, leur moyenne glissante sur 20 séances. La zone ombrée est repérée après observation de toute la période."
    )
    k = int(z.Carre.idxmax())
    st.info(
        f"Le {jour(t.Date[k])}, le rendement de {fr(t.Rendement[k]*100,3)} % donne un carré de {fr(t.Carre[k]*10000,3)} pts². Une hausse et une baisse de même amplitude donnent le même carré. Plusieurs grands carrés rapprochés suggèrent un regroupement de volatilité."
    )
    st.caption(
        f"Le zoom modifie le graphique uniquement. Le CSV contient les {len(t)} séances en décimal. Les 19 premières moyennes sont indisponibles."
    )
    exporter(t, f"B02_regroupements_{periode}.csv")


def autocorrelations(u, periode):
    st.subheader("Comment la série et ses carrés se comportent-ils dans le temps ?")
    a, b = st.columns([2, 1])
    cle = a.selectbox(
        "Série à examiner",
        [k for k in SERIES if k in u],
        format_func=SERIES.get,
        key="acf_source_" + periode,
    )
    k = b.slider("Retard en séances", 1, 20, 2)
    x = serie(u, cle)
    t = correlogramme(x)
    borne = t.Repere_95[0]
    cartes(
        ("Retard", str(k), f"Sur {fr(len(x),0)} observations"),
        ("ACF de la série", fr(t.ACF[k - 1], 4), "Séances de décalage", VERT),
        ("ACF des carrés", fr(t.ACF_carre[k - 1], 4), "Même décalage", BLEU),
        ("Repères à 95 %", "± " + fr(borne, 4), "Approximation sous bruit blanc"),
    )
    fig = go.Figure()
    for col, nom, c in [("ACF", "Série", VERT), ("ACF_carre", "Carrés", BLEU)]:
        fig.add_trace(
            go.Bar(
                x=t.Retard,
                y=t[col],
                name=nom,
                marker_color=c,
                hovertemplate=nom + " · %{y:.4f}<extra></extra>",
            )
        )
    fig.add_vrect(
        x0=k - 0.49, x1=k + 0.49, fillcolor="#F2B24E", opacity=0.22, line_width=0, layer="below"
    )
    for limite in [-borne, borne]:
        fig.add_hline(y=limite, line_color="#637A92", line_dash="dot", line_width=1.4)
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        height=330,
        margin=dict(l=10, r=12, b=10, t=8),
        font=dict(family="Arial", size=12, color="#50677b"),
        legend=dict(orientation="h", y=1.03, yanchor="bottom"),
        hovermode="x unified",
        separators=", ",
    )
    fig.update_xaxes(title="Retard en séances", dtick=1, showgrid=False)
    fig.update_yaxes(zerolinecolor="#97A9BD", gridcolor="#E7EDF2", title="Autocorrélation")
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})
    st.markdown(
        f"Au retard **{k}**, on compare chaque valeur à celle observée **{k} séance{'s' if k>1 else ''} plus tôt**. La barre verte mesure leur corrélation linéaire. La violette refait le calcul sur leurs carrés."
    )
    st.caption(
        "Les pointillés indiquent ±1,96 / √N. Ce sont des repères individuels approximatifs. Une barre isolée peut les dépasser par hasard. ARCH-LM teste plusieurs retards ensemble."
    )
    t.insert(0, "Serie", SERIES[cle])
    t.insert(1, "N", len(x))
    exporter(t, f"B02_acf_{periode}_{cle}.csv")


def tests_arch(u, periode):
    st.subheader("Les erreurs passées au carré aident-elles à expliquer celle du jour ?")
    a, b = st.columns(2)
    q = a.selectbox("Retards testés ensemble", RETARDS, index=1, key="arch_q")
    seuil = b.selectbox(
        "Seuil de décision",
        SEUILS,
        index=1,
        format_func=lambda v: f"{v:.0%}".replace("%", " %"),
        key="arch_alpha",
    )
    t = diagnostics(u, q, seuil)
    st.markdown(
        f"**Hypothèse nulle H₀** · Les coefficients des {q} retards du carré de l’erreur sont tous nuls. On rejette H₀ si la p-value est inférieure à {fr(100*seuil,0)} %."
    )
    for i, r in t.iterrows():
        st.markdown(f"**{r.Serie}** · {jour(r.Debut)} → {jour(r.Fin)}")
        cartes(
            ("Résidus", fr(r.N, 0), f"{fr(r.N_utile,0)} après décalage"),
            ("Statistique LM", fr(r.LM, 4), f"χ² à {q} degrés de liberté"),
            ("p-value", proba(r.p_value), "Seuil de " + fr(seuil, 2), BLEU),
            (
                "Décision",
                "Rejet de H₀" if r.Rejet else "Non-rejet",
                "Effet ARCH détecté" if r.Rejet else "Effet ARCH non détecté",
                VERT,
            ),
        )
    if periode == "train":
        texte = (
            "Les carrés des résidus présentent une dépendance aux retards étudiés. Cela motive l’étude de modèles de volatilité comme ARCH et GARCH. Ce test ne choisit ni la famille ni l’ordre du modèle."
            if t.Rejet.iloc[0]
            else "Les résidus ne fournissent pas assez d’éléments pour détecter un effet ARCH aux retards étudiés. D’autres formes de dépendance restent possibles."
        )
    elif t.Rejet.iloc[1]:
        texte = "Un effet ARCH reste détectable après division par la volatilité prévue. Examine la série standardisée et les journées extrêmes avant d’interpréter le modèle."
    elif t.Rejet.iloc[0]:
        texte = "Un effet ARCH est détecté dans les erreurs brutes et ne l’est plus après standardisation. Ce constat est compatible avec une meilleure prise en compte de la volatilité."
    else:
        texte = "Aucun effet ARCH n’est détecté sur ces deux séries aux retards étudiés. Comme le test ne rejette déjà pas H₀ sur les erreurs brutes, on ne peut pas attribuer ce résultat à GARCH."
    st.info(texte)
    st.caption(
        "Un non-rejet ne prouve pas une variance constante. La p-value ne mesure ni la probabilité que H₀ soit vraie ni la qualité des prévisions. Les essais à plusieurs retards sont exploratoires."
    )
    with st.expander("Comment retrouver la statistique LM ?"):
        st.write(
            "On explique le carré du résidu par une constante et ses propres valeurs passées. Le R² mesure la part de variation expliquée dans cette régression auxiliaire."
        )
        st.latex(r"e_t^2 = a_0 + a_1e_{t-1}^2 + \cdots + a_qe_{t-q}^2 + u_t")
        for _, r in t.iterrows():
            st.markdown(
                f"**{r.Serie}** · LM = ({r.N_utile} − {r.Correction}) × {fr(r.R2,8)} ≈ **{fr(r.LM,4)}**"
            )
        st.write(
            "Sur Train, la correction de 11 tient compte de la constante et des dix coefficients ajustés sur la série. En validation, la correction est nulle car les prévisions sont déjà enregistrées. La p-value est calculée avec la loi du χ² à q degrés de liberté."
        )
    with st.expander("Voir les résidus utilisés"):
        lignes = u.iloc[10:].copy() if periode == "train" else u.copy()
        for c in ["Erreur_AR", "Erreur_RF", "Standardisee"]:
            if c in lignes:
                lignes[c + "_carre"] = lignes[c] ** 2
        st.caption(
            "Rendements et erreurs brutes en décimal. Les erreurs standardisées sont sans unité. La date est celle du rendement observé."
        )
        st.dataframe(lignes, hide_index=True, width="stretch", height=270)
        st.download_button(
            "Exporter les résidus",
            lignes.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"B02_residus_{periode}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    exporter(t, f"B02_ARCH_LM_{periode}_{q}.csv")


def afficher(fichier_train):
    with st.container(border=True, key="graphique"):
        a, b = st.columns([1, 1.7], vertical_alignment="bottom")
        periode = a.selectbox("Échantillon du diagnostic", [TRAIN, VAL], key="arch_periode")
        vue = b.segmented_control("Analyse", VUES, default=VUES[0], key="arch_analyse") or VUES[0]
        if periode == TRAIN:
            u = apprentissage(lire(fichier_train))
            nom = "train"
            st.caption(
                "Train · 1 257 rendements IWM. Pour le test, un modèle AR(10) pédagogique explique le rendement par les dix précédents. Il est ajusté uniquement sur Train et fournit 1 247 résidus. Ce calcul est distinct des prévisions Random Forest."
            )
        else:
            u = validation(synthese(lire(MARCHE), lire(RISQUE)))
            nom = "validation"
            st.caption(
                "Validation · 501 séances cibles. Erreur RF = rendement observé − prévision Random Forest. Erreur standardisée = erreur RF / volatilité GARCH prévue pour la même séance. Les prévisions du D06 sont conservées."
            )
        if vue == VUES[0]:
            chocs(u, nom)
        elif vue == VUES[1]:
            autocorrelations(u, nom)
        else:
            tests_arch(u, nom)

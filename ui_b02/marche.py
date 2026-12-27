"""Vue 01 • Explorer IWM et SPY sur Train ou Validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .commun import (
    RACINE,
    MARCHE,
    VERT,
    BLEU,
    ROUGE,
    lire,
    titre,
    cartes,
    fr,
    pct,
    tracer,
    exporter,
)
from .donnees_marche import PERIODES, alertes, verifier_cours, telecharger, acquisition

BASE = Path(MARCHE).parent


def choisir_periode():
    # Le choix de la page Marché ne modifie jamais le jeu utilisé pour le D06.
    disponible = (RACINE / BASE / "train.csv").is_file()
    options = list(PERIODES) if disponible else ["Validation"]
    st.radio(
        "Échantillon",
        options,
        key="periode_marche",
        format_func=lambda p: "Train · 2018–2022" if p == "Train" else "Validation · 2023–2024",
        label_visibility="collapsed",
    )
    st.caption("CSV locaux · Mode démo")
    if not disponible:
        st.caption("Train indisponible · train.csv absent")


def afficher():
    periode = st.session_state.get("periode_marche", "Validation")
    chemin = (BASE / PERIODES[periode][0]).as_posix()
    try:
        df = verifier_cours(lire(chemin), periode)
    except (OSError, KeyError, ValueError) as erreur:
        st.error(f"Lecture impossible de {chemin} · {erreur}")
        return
    titre(
        "01",
        "Marché",
        f"{periode} · IWM, petites capitalisations américaines · SPY, référence S&P 500",
    )
    gauche, centre, droite = st.columns([1, 1.45, 1.4])
    actif = gauche.segmented_control(
        "Actif", ["IWM", "SPY"], default="IWM", selection_mode="single"
    )
    actif = actif or "IWM"
    vue = centre.selectbox(
        "Graphique", ["Comparaison · base 100", "Clôture ajustée", "Chandeliers", "Rendements"]
    )
    plage = droite.date_input(
        "Période",
        value=(df.Date.min().date(), df.Date.max().date()),
        min_value=df.Date.min().date(),
        max_value=df.Date.max().date(),
        format="DD/MM/YYYY",
        key=f"dates_{periode}",
    )
    if len(plage) != 2:
        st.info("Choisis la date de fin.")
        return

    # Le rendement de la période compare la première et la dernière clôture affichées.
    d = df.loc[df.Date.between(*map(pd.Timestamp, plage))].copy()
    if len(d) < 3:
        st.info("Choisis une période avec au moins trois séances de marché.")
        return
    cours = d[f"{actif}_Close"]
    volume = d[f"{actif}_Volume"]

    rendements = cours.pct_change()
    perf = cours.iloc[-1] / cours.iloc[0] - 1
    vol = rendements.std() * np.sqrt(252)
    cartes(
        (f"Clôture {actif}", fr(cours.iloc[-1]) + " $", d.Date.iloc[-1].strftime("%d/%m/%Y")),
        ("Performance", pct(perf), "Sur la période", VERT if perf >= 0 else ROUGE),
        ("Volatilité annualisée", fr(100 * vol) + " %", "252 séances par an"),
        ("Volume moyen", fr(volume.mean() / 1e6, 1) + " M", "Parts par séance"),
    )

    moyennes = []
    if vue in ("Clôture ajustée", "Chandeliers"):
        moyennes = st.multiselect(
            "Moyennes mobiles · nombre de séances", [5, 10, 20, 50], default=[20], key="moyennes"
        )
    with st.container(border=True, key="graphique"):
        a, b = st.columns([3, 1])
        a.subheader("Évolution des cours" if vue != "Rendements" else "Rendements journaliers")
        b.markdown(
            f'<div style="text-align:right;color:#60748b;font-size:13px;padding-top:9px">{len(d)} séances</div>',
            unsafe_allow_html=True,
        )
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.07
        )
        if vue.startswith("Comparaison"):
            autre = "SPY" if actif == "IWM" else "IWM"
            for ticker in [actif, autre]:
                prix = d[f"{ticker}_Close"]
                fig.add_trace(
                    go.Scatter(
                        x=d.Date,
                        y=100 * prix / prix.iloc[0],
                        name=ticker,
                        mode="lines",
                        hovertemplate="%{y:.2f}<extra></extra>",
                        line=dict(
                            color=VERT if ticker == "IWM" else BLEU,
                            width=2.3 if ticker == actif else 1.7,
                        ),
                    ),
                    row=1,
                    col=1,
                )
            fig.add_hline(y=100, line_dash="dot", line_color="#8ea1b3", row=1, col=1)
            fig.update_yaxes(title="Base 100", row=1, col=1)
        elif vue == "Chandeliers":
            fig.add_trace(
                go.Candlestick(
                    x=d.Date,
                    open=d[f"{actif}_Open"],
                    high=d[f"{actif}_High"],
                    low=d[f"{actif}_Low"],
                    close=cours,
                    name=actif,
                    increasing_line_color=VERT,
                    decreasing_line_color=ROUGE,
                ),
                row=1,
                col=1,
            )
            fig.update_layout(xaxis_rangeslider_visible=False)
            fig.update_yaxes(title="USD", row=1, col=1)
        elif vue == "Rendements":
            fig.add_trace(
                go.Bar(
                    x=d.Date,
                    y=100 * rendements,
                    name=actif,
                    marker_color=np.where(rendements >= 0, VERT, ROUGE),
                ),
                row=1,
                col=1,
            )
            fig.update_yaxes(ticksuffix=" %", row=1, col=1)
        else:
            fig.add_trace(
                go.Scatter(x=d.Date, y=cours, name=actif, mode="lines", line_color=VERT),
                row=1,
                col=1,
            )
            fig.update_yaxes(title="USD", row=1, col=1)
        # On calcule sur le passé du même échantillon avant de filtrer les dates.
        for n in moyennes:
            moyenne = df[f"{actif}_Close"].rolling(n, min_periods=n).mean().loc[d.index]
            if moyenne.notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=d.Date,
                        y=moyenne,
                        mode="lines",
                        name=f"MM {n}",
                        line_color={5: "#cd6f29", 10: "#3686cd", 20: BLEU, 50: "#b83f75"}[n],
                    ),
                    row=1,
                    col=1,
                )
            else:
                st.caption(f"MM {n} · Historique insuffisant sur la période choisie.")
        fig.add_trace(
            go.Bar(
                x=d.Date,
                y=volume / 1e6,
                name=f"Volume {actif} (M)",
                marker_color="#91aeca",
                hovertemplate="%{y:.2f} M<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title="Millions", row=2, col=1)
        if len(d) < 70:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        tracer(fig, 380)
        if vue.startswith("Comparaison"):
            st.caption(
                "Chaque courbe vaut 100 à la première clôture. Le volume correspond à l’actif sélectionné."
            )
        elif vue == "Rendements":
            st.caption(
                "Variation simple entre deux clôtures. La première séance sert de point de départ."
            )

        elif moyennes:
            st.caption(
                "Une MM de N séances utilise les N dernières clôtures, séance courante comprise, dans le même échantillon."
            )

    if vue == "Rendements":
        distribution(rendements.dropna(), actif)

    with st.expander("Données, qualité et export"):
        st.markdown(f"**Yahoo Finance · {periode}** · {len(d)} séances communes à IWM et SPY")
        st.caption(
            f"Cours journaliers en USD ajustés par Yahoo Finance, volumes non ajustés. Dates de séance du marché américain, heure de New York. Acquisition D02 · {acquisition(RACINE)}."
        )
        st.code(chemin, language=None)
        st.write("Dates uniques · Prix et volumes renseignés · Hauts et bas cohérents")
        st.caption(
            "Les contrôles portent sur les lignes disponibles. Ils ne détectent pas les jours de cotation absents des deux séries."
        )
        anomalies = alertes(d, actif)
        if len(anomalies):
            st.warning(
                f"{len(anomalies)} séance(s) à examiner pour {actif}. Les données sont conservées."
            )
            st.dataframe(anomalies, hide_index=True, width="stretch")
        else:
            st.write(f"Aucune alerte de variation ou de volume pour {actif}.")
        st.caption(
            "Alertes exploratoires · variation absolue supérieure à 10 %, volume nul ou inférieur à 1 % du volume médian affiché."
        )
        extrait = d[
            ["Date"] + [f"{actif}_{c}" for c in ("Open", "High", "Low", "Close", "Volume")]
        ].copy()
        extrait["Rendement_simple"] = rendements
        st.dataframe(extrait.sort_values("Date", ascending=False), hide_index=True, width="stretch")
        exporter(extrait, f"{actif}_{periode}_marche.csv")

    actualisation(periode, d)


def distribution(r, actif):
    with st.container(border=True):
        st.subheader(f"Distribution des rendements · {actif}")
        a, b = st.columns([3, 1])
        with a:
            fig = go.Figure(go.Histogram(x=r * 100, nbinsx=35, marker_color=VERT, name=actif))
            fig.add_vline(x=0, line_color="#53677f", line_dash="dot")
            fig.update_layout(
                height=260,
                bargap=0.06,
                margin=dict(l=8, r=10, b=10, t=12),
                xaxis_title="Rendement journalier (%)",
                yaxis_title="Séances",
            )
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        with b:
            st.metric("Hausse", f"{int((r>0).sum())} / {len(r)}")
            st.metric("Meilleure séance", pct(r.max()))
            st.metric("Pire séance", pct(r.min()))
        st.caption(
            "L’axe horizontal regroupe les rendements simples par intervalle. La hauteur indique le nombre de séances."
        )


def actualisation(periode, d):
    with st.expander("Actualisation contrôlée · Yahoo Finance"):
        st.write(
            "Comparer les cours ajustés en ligne avec la période affichée pour IWM et SPY. Une révision des ajustements peut modifier les cours passés."
        )
        st.caption(
            "Connexion uniquement au clic. Le téléchargement reste en mémoire. Les CSV du projet et les résultats D06 restent inchangés."
        )
        cle = (periode, d.Date.min(), d.Date.max())
        if st.button("Vérifier en ligne", icon=":material/cloud_download:"):
            st.session_state.pop("nouveaux_cours", None)
            try:
                with st.spinner("Contrôle des deux historiques…"):
                    frais, horodatage = telecharger(periode, d)
                st.session_state.nouveaux_cours = (cle, frais, horodatage)
            except ImportError:
                st.warning(
                    "Pour le mode en ligne, installe yfinance dans cet environnement Python."
                )
            except Exception as erreur:
                st.warning(
                    f"Actualisation refusée. Les données locales restent disponibles. Détail · {str(erreur)[:180]}"
                )
        result = st.session_state.get("nouveaux_cours")
        if not result or result[0] != cle:
            return
        _, frais, instant = result
        st.success(f"{len(frais)} séances communes vérifiées · {instant:%d/%m/%Y à %H h %M UTC}")
        ecarts = (frais.set_index("Date") - d.set_index("Date")).abs()
        st.write(
            f"Écart absolu maximal des clôtures · IWM {fr(ecarts.IWM_Close.max(),4)} USD · SPY {fr(ecarts.SPY_Close.max(),4)} USD"
        )
        st.dataframe(frais.tail(5), hide_index=True, width="stretch")
        st.download_button(
            "Télécharger la copie vérifiée",
            frais.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"Yahoo_IWM_SPY_{periode}_{instant:%Y%m%d_%H%M%S}UTC.csv",
            mime="text/csv",
        )

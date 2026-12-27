"""Atelier GARCH et contrôles de risque sur le calendrier du D06."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from src.features import create_features, get_feature_columns
from src.risk import (
    reglage,
    suite,
    couverture,
    ajuster_garch,
    construire_rf,
    indicateurs,
    seuils,
    PARAMS,
)
from .moteur import TRAIN_ML, params_rf, bilan_risque, simuler_validation
from .commun import VERT, BLEU, ROUGE, MARCHE, RISQUE, lire, cartes, tracer, fr, exporter
from .volatilite import synthese
from .poste import position, jour, pourcent, onglet


def entrainer(train, prix, d):
    t = lire(TRAIN_ML)
    params = params_rf()
    erreurs = construire_rf(t, params, True)
    par, h = ajuster_garch(erreurs)
    rf = construire_rf(t, params)
    p = pd.concat([train.sort_values("Date").tail(25), prix.sort_values("Date")], ignore_index=True)
    p["Split"] = "demo"
    x = create_features(p).set_index("Date")[get_feature_columns()]
    # Une prévision de transition pour le 3 janvier, hors score.
    mu = rf.predict(x.loc[train.Date.max() :].iloc[:-1].to_numpy(float))
    if not np.allclose(mu[1:], d.Prevision, rtol=0, atol=1e-8):
        raise ValueError("Le réentraînement RF ne correspond pas aux prévisions D06.")
    e = prix.sort_values("Date").IWM_Return.to_numpy() - mu
    return par, np.sqrt(suite(par, e[:-1], h)[1:])


def atelier(train):
    prix = lire(MARCHE)
    d = synthese(prix, lire(RISQUE))
    par = reglage(lire(PARAMS))
    a, b = st.columns([2, 1], vertical_alignment="center")
    a.subheader("Random Forest + GARCH(1,1)")
    a.caption("Cinq découpages chronologiques · 1 030 erreurs hors bloc sur Train · Loi de Student")
    if b.button("Réentraîner GARCH", type="primary", icon=":material/play_arrow:", width="stretch"):
        with st.spinner("Réentraînement de la forêt sur les cinq blocs et estimation GARCH…"):
            st.session_state["refit_garch"] = entrainer(lire(train), prix, d)
    essai = st.session_state.get("refit_garch")
    choix = (
        st.radio("Source", ["Référence D06", "Essai local"], horizontal=True, index=1)
        if essai is not None
        else "Référence D06"
    )
    if choix == "Essai local":
        par, sigma = essai
        st.caption(
            "Essai local · Initialisation à la moyenne des carrés sur Train. Le backtest de référence reste inchangé."
        )
    else:
        sigma = d.Sigma.to_numpy()
    w, a, b, nu = par
    p = suite(par, d.Realise.to_numpy()[:-1] - d.Prevision.to_numpy()[:-1], sigma[0] ** 2)
    if not np.allclose(np.sqrt(p), sigma, rtol=0, atol=1e-12):
        raise ValueError("Incohérence de la récurrence GARCH avec les données locales.")
    cartes(
        ("ω", fr(w, 9), "Variance en décimal²"),
        ("α", fr(a, 5), "Dernière erreur au carré", BLEU),
        ("β", fr(b, 5), "Variance précédente", VERT),
        ("α + β", fr(a + b, 5), "Student · ν = " + fr(nu, 3)),
    )
    vue = onglet(["Prévisions", "Calcul par séance", "Scénario de choc"], "garch_detail")
    t = d[["Date", "Target_Date", "Prevision", "Realise", "IWM_Vol_20"]].copy()
    t["Sigma_D06"] = d.Sigma
    t["Sigma"] = sigma
    t["Z"] = (t.Realise - t.Prevision) / t.Sigma
    if vue == "Scénario de choc":
        x = st.slider("Erreur simulée (%)", -10.0, 10.0, -5.0, 0.25)
        sol = w / (1 - a - b)
        initial = w + a * (x / 100) ** 2 + b * sol
        h = np.arange(1, 91)
        v = np.sqrt(sol + (initial - sol) * (a + b) ** (h - 1))
        st.caption(
            "La variance initiale est celle de long terme. Chaque point est la racine de la variance prévue de l’innovation à cet horizon."
        )
        fig = go.Figure(go.Scatter(x=h, y=v * 100, line_color=VERT))
        fig.add_hline(y=np.sqrt(sol) * 100, line_dash="dot", line_color=BLEU)
        fig.update_layout(
            template="plotly_white",
            height=285,
            margin=dict(l=0, r=5, t=12, b=0),
            xaxis_title="Horizon en séances",
            yaxis_ticksuffix=" %",
        )
        st.plotly_chart(fig, width="stretch", theme=None)
        exporter(pd.DataFrame({"Horizon": h, "Choc": x / 100, "Sigma": v}), "GARCH_scenario.csv")
        return
    if vue == "Calcul par séance":
        i = st.selectbox(
            "Décision → séance prévue",
            range(1, len(t)),
            index=492,
            format_func=lambda i: jour(t.Date[i]) + " → " + jour(t.Target_Date[i]),
        )
        erreur = t.Realise[i - 1] - t.Prevision[i - 1]
        parts = np.array([w, a * erreur**2, b * sigma[i - 1] ** 2])
        st.write(
            f"Erreur RF du {jour(t.Date[i])} · {fr(100*erreur,4)} %   ·   Volatilité prévue la veille · {fr(100*sigma[i-1],4)} %"
        )
        st.latex(r"\sigma_{t+1}^2=\omega+\alpha\varepsilon_t^2+\beta\sigma_t^2")
        fig = go.Figure()
        for n, q, c in zip(["Constante", "Choc", "Mémoire"], parts, ["#C88331", BLEU, VERT]):
            fig.add_bar(
                x=[q / parts.sum() * 100],
                y=["Variance"],
                orientation="h",
                name=n + " · " + fr(100 * q / parts.sum(), 1) + " %",
                marker_color=c,
            )
        fig.update_layout(
            barmode="stack",
            height=125,
            template="plotly_white",
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=0, r=0, t=15, b=5),
            xaxis_ticksuffix=" %",
        )
        st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})
        st.markdown(
            " + ".join(fr(q, 10) for q in parts)
            + f" ≈ **{fr(parts.sum(),10)}** · Volatilité du {jour(t.Target_Date[i])} **{fr(100*sigma[i],4)} %**"
        )
        st.caption(
            "La première prévision initialise le calcul. Les 500 suivantes sont vérifiées à partir des erreurs déjà observées."
        )
    else:
        fig = go.Figure()
        for n, v, c in [
            ("GARCH · " + choix, sigma, VERT),
            ("Historique · 20 séances", t.IWM_Vol_20, BLEU),
        ]:
            fig.add_scatter(name=n, x=t.Date, y=100 * v, line_color=c, mode="lines")
        if choix == "Essai local":
            fig.add_scatter(
                name="D06", x=t.Date, y=t.Sigma_D06 * 100, line=dict(color="#BD7520", dash="dot")
            )
        fig.update_yaxes(ticksuffix=" %")
        tracer(fig, 300)
        mae, ql = indicateurs(t.Realise, t.Prevision, sigma)
        st.caption(
            f"501 décisions · Historique à la clôture et prévision pour la séance suivante · MAE sur l’erreur absolue {fr(mae,6)} · QLIKE {fr(ql,5)}"
        )
    exporter(t, "B02_GARCH_validation.csv")


def controles():
    d = synthese(lire(MARCHE), lire(RISQUE))
    choix = onglet(
        ["Couverture VaR et ES", "Comparaison ARCH et GARCH", "Exposition"], "risque_verif"
    )
    if choix == "Exposition":
        st.subheader("Plafond journalier et poids exécuté")
        st.caption(
            "Portefeuille RF + GARCH · Cible de volatilité de 15 % par an · 0 à 100 % investis"
        )
        exporter(position(simuler_validation()), "B02_limites.csv")
    elif choix == "Couverture VaR et ES":
        table = pd.DataFrame(
            [couverture(d.Perte, d[f"VaR_{q}"], d[f"ES_{q}"], q) for q in (95, 99)]
        )
        st.subheader("Fréquence et gravité des pertes · RF + GARCH")
        for _, r in table.iterrows():
            cartes(
                (
                    f"VaR {int(r['Niveau (%)'])} %",
                    str(int(r["Dépassements"])) + " / 501",
                    fr(r.Attendus) + " attendus",
                ),
                (
                    "Kupiec · p-value",
                    fr(r["Kupiec p"], 4),
                    "Rejet à 5 %" if r["Kupiec p"] < 0.05 else "Non-rejet à 5 %",
                    BLEU,
                ),
                (
                    "Perte moyenne",
                    fr(r["Perte si dépassement (%)"], 3) + " %",
                    "Jours de dépassement",
                ),
                ("ES prévue", fr(r["ES prévue ces jours (%)"], 3) + " %", "Mêmes jours", VERT),
            )
        st.caption(
            "Kupiec contrôle la fréquence globale des dépassements de VaR. La comparaison des pertes et de l’ES est descriptive. Elle ne teste pas l’indépendance des dépassements."
        )
        exporter(table, "B02_couverture.csv")
    else:
        st.subheader("Qualité des prévisions de risque · 11 modèles de rendement")
        t = bilan_risque()
        q = t.pivot(index="Modèle", columns="Risque", values=["MAE", "QLIKE"])
        q.columns = [" · ".join(c) for c in q.columns]
        st.dataframe(q.round(6), width="stretch", height=460)
        st.caption(
            "501 cibles par ligne · MAE entre σ et l’erreur absolue de rendement. QLIKE moyen = log(σ²) + erreur² / σ². Comparer les deux méthodes sur une même ligne, en privilégiant les valeurs faibles."
        )
        exporter(t, "B02_comparatif_volatilite.csv")

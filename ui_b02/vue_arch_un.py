"""Atelier ARCH(1) de la page Risque."""

from time import perf_counter
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from .commun import MARCHE, VERT, BLEU, ROUGE, lire, cartes, fr, tracer, exporter
from .arch_un import entrainer, prevoir, scenario, archive, variance
from .diagnostic_arch import test_lm

SOURCES = "reports/risk_ml/volatilite_validation.csv"
VUES = ("Calcul par séance", "Simuler un choc", "Volatilités", "Résidus standardisés")
OR = "#B56819"


def pct(v):
    return fr(100 * v, 4) + " %"


def jour(v):
    return v.strftime("%d/%m/%Y")


def choisir(d):
    ss = st.session_state
    if "date_arch1" not in ss:
        reperes = d.index[d.Date.eq("2024-12-18")]
        ss["date_arch1"] = ss.get("archive_date_arch1", int(reperes[0]) if len(reperes) else 0)
    a, b, c = st.columns([5, 1, 1], vertical_alignment="bottom")
    i = a.selectbox(
        "Clôture de décision → séance prévue",
        range(len(d)),
        key="date_arch1",
        format_func=lambda k: jour(d.Date[k]) + " → " + jour(d.Target_Date[k]),
    )
    b.button(
        "Préc.",
        key="prec_arch1",
        width="stretch",
        disabled=i == 0,
        on_click=ss.update,
        args=({"date_arch1": i - 1},),
    )
    c.button(
        "Suiv.",
        key="suiv_arch1",
        width="stretch",
        disabled=i == len(d) - 1,
        on_click=ss.update,
        args=({"date_arch1": i + 1},),
    )
    ss["archive_date_arch1"] = i
    return i


def calcul(d, i, m):
    r = d.iloc[i]
    part = r.Contribution / r.Variance
    cartes(
        ("Rendement du jour", pct(r.Rendement_t), jour(r.Date)),
        ("Prévision AR(10)", pct(r.Moyenne_t), "Pour cette même séance"),
        ("Erreur du jour", pct(r.Erreur_t), "Observé − prévu", BLEU),
        ("Volatilité ARCH(1)", pct(r.Sigma_ARCH), "Pour le " + jour(r.Target_Date), VERT),
    )
    st.subheader("1 · Mesurer le choc à la clôture")
    st.markdown(
        f"Le {jour(r.Date)}, le rendement observé vaut **{pct(r.Rendement_t)}**. Le modèle AR(10) anticipait **{pct(r.Moyenne_t)}**. L’erreur vaut donc **{pct(r.Erreur_t)}**, soit {fr(r.Erreur_t,8)} en décimal."
    )
    st.subheader("2 · Calculer la variance de la séance suivante")
    st.markdown(
        f"**ω + α × ε²** ≈ {fr(m.omega,10)} + {fr(m.alpha,6)} × ({fr(r.Erreur_t,8)})² ≈ **{fr(r.Variance,10)}**"
    )
    st.html(
        f'<div style="display:flex;height:14px;border-radius:6px;overflow:hidden"><span style="width:{100*(1-part):.7f}%;background:{VERT}"></span><span style="flex:1;background:{BLEU}"></span></div><div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;padding-top:7px;font-size:14px;font-weight:600"><span style="color:#007667">Part fixe ω · {fr(100*(1-part),1)} %</span><span style="color:{BLEU}">Part du choc αε² · {fr(100*part,1)} %</span></div>'
    )
    st.caption(
        "Les deux parts s’additionnent dans la variance, avant la racine carrée. Leur proportion varie selon la taille de l’erreur."
    )
    st.subheader("3 · Revenir à une volatilité journalière")
    st.markdown(
        f"σ = √{fr(r.Variance,10)} ≈ {fr(r.Sigma_ARCH,8)} ≈ **{pct(r.Sigma_ARCH)}** pour le {jour(r.Target_Date)}."
    )
    st.info(
        f"À cette date de décision, la volatilité historique sur 20 séances vaut {pct(r.Historique_20)}. ARCH(1) utilise directement le dernier choc au carré pour prévoir la dispersion de la prochaine erreur."
    )
    with st.expander("Que s’est-il passé à la séance suivante ?"):
        st.write(
            f"Le {jour(r.Target_Date)}, IWM a réalisé {pct(r.Realise)}. L’AR(10) prévoyait {pct(r.Prevision_AR)}. L’écart de {pct(r.Erreur_cible)} représente {fr(r.Z,3)} écart(s)-type(s) prévus."
        )
        st.caption(
            "Cette observation sert à évaluer la prévision. Elle devient disponible à la clôture de la séance cible."
        )
    st.caption(
        "L’export contient les 501 décisions, les paramètres et les réalisations. Les rendements sont en décimal."
    )
    exporter(d, "B02_AR10_ARCH1_validation.csv")


def choc(m):
    st.subheader("Que devient le risque après une surprise ?")
    st.caption(
        "Ici, le choc est l’erreur du modèle de rendement. Les paramètres et les résultats de validation restent inchangés."
    )
    valeur = st.slider(
        "Erreur du jour en points de pourcentage",
        min_value=-10.0,
        max_value=10.0,
        value=-5.0,
        step=0.25,
        key="choc_arch1",
    )
    s = scenario(m, valeur / 100)
    cartes(
        ("Choc simulé", fr(valeur, 2) + " %", "Erreur du jour", BLEU),
        ("Volatilité à J+1", pct(s.Racine_variance[0]), "Après le choc", VERT),
        ("À J+10", pct(s.Racine_variance.iloc[-1]), "Racine de la variance prévue"),
        ("Niveau de long terme", pct(s.Vol_long_terme[0]), "√(ω / (1 − α))"),
    )
    f = go.Figure()
    f.add_trace(
        go.Scatter(
            x=s.Horizon,
            y=s.Racine_variance * 100,
            line=dict(color=VERT, width=3),
            mode="lines+markers",
            name="Racine de la variance prévue",
            hovertemplate="%{y:.4f} %<extra></extra>",
        )
    )
    f.add_trace(
        go.Scatter(
            x=s.Horizon,
            y=s.Vol_long_terme * 100,
            line=dict(color=OR, dash="dot"),
            mode="lines",
            name="Long terme",
            hovertemplate="%{y:.4f} %<extra></extra>",
        )
    )
    f.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=15, t=12, b=10),
        hovermode="x unified",
        separators=", ",
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    )
    f.update_xaxes(
        tickmode="array",
        tickvals=list(range(1, 11)),
        ticktext=[f"J+{i}" for i in range(1, 11)],
        showgrid=False,
    )
    f.update_yaxes(ticksuffix=" %", rangemode="tozero")
    st.plotly_chart(f, theme=None, width="stretch", config={"displaylogo": False})
    st.markdown(
        f"Une erreur de **+{fr(abs(valeur))} %** ou de **−{fr(abs(valeur))} %** produit la même volatilité à J+1, car ARCH élève l’erreur au carré."
    )
    st.caption(
        "À partir de J+2, les chocs futurs sont inconnus. On remplace leur carré par son espérance conditionnelle et on calcule h suivant = ω + α × h précédent. Chaque point représente la racine de la variance de l’innovation à cet horizon, sans cumul."
    )
    exporter(s, "B02_ARCH1_scenario.csv")


def courbes(d, i):
    a, b = st.columns([1, 2], vertical_alignment="bottom")
    mode = a.selectbox(
        "Période affichée", ["Autour de la date", "Toute la validation"], key="mode_arch1"
    )
    ref = b.checkbox("Afficher aussi Random Forest + ARCH(1) du D06", key="ref_arch1")
    noms = [
        ("Sigma_ARCH", "AR(10) + ARCH(1)", VERT),
        ("Historique_20", "Historique · 20 séances", BLEU),
    ]
    if ref:
        try:
            d = archive(d, lire(SOURCES))
            noms.append(("Sigma_RF_ARCH", "RF + ARCH(1) · D06", OR))
        except (OSError, ValueError, KeyError) as e:
            st.warning(f"Référence facultative indisponible · {e}")
    q = d if mode.startswith("Toute") else d.iloc[max(0, i - 32) : i + 15]
    r = d.iloc[i]
    kpis = [
        (nom, pct(r[col]), jour(r.Date if col == "Historique_20" else r.Target_Date), c)
        for col, nom, c in noms
    ]
    cartes(*kpis)
    fig = go.Figure()
    for col, nom, c in noms:
        fig.add_trace(
            go.Scatter(
                x=q.Date,
                y=100 * q[col],
                name=nom,
                mode="lines",
                line=dict(color=c, width=2),
                hovertemplate=nom + " · %{y:.4f} %<extra></extra>",
            )
        )
    fig.add_vline(x=r.Date.to_pydatetime(), line_color="#344F65", line_dash="dash", line_width=1)
    fig.update_yaxes(ticksuffix=" %", rangemode="tozero")
    if len(q) < 100:
        fig.update_xaxes(
            tickmode="array",
            tickvals=q.Date.iloc[::6].tolist(),
            ticktext=q.Date.dt.strftime("%d/%m").iloc[::6].tolist(),
        )
    tracer(fig, 335)
    st.markdown(
        f"Le trait marque la clôture du **{jour(r.Date)}**. La courbe historique résume les 20 rendements déjà observés. Chaque prévision ARCH tracée à cette date vise le **{jour(r.Target_Date)}**."
    )
    if len(noms) > 2:
        st.caption(
            "La référence RF + ARCH est lue dans les archives du D06. Elle utilise un autre modèle de rendement. Un écart entre les courbes peut aussi provenir des erreurs de ce modèle."
        )
    st.caption(f"Export des {len(q)} décisions affichées · Volatilités en décimal")
    exporter(q[["Date", "Target_Date"] + [col for col, _, _ in noms]], "B02_ARCH1_volatilites.csv")


def residus(d, i):
    r = d.iloc[i]
    cartes(
        ("Erreur sur la cible", pct(r.Erreur_cible), jour(r.Target_Date)),
        ("Volatilité prévue", pct(r.Sigma_ARCH), "Calculée le " + jour(r.Date), VERT),
        ("Résidu standardisé", fr(r.Z, 4), "Erreur / volatilité prévue", BLEU),
        ("Écart-type des z", fr(d.Z.std(ddof=1), 4), "Sur les 501 cibles"),
    )
    st.markdown(
        f"Le **{jour(r.Target_Date)}**, z = ({fr(r.Realise,7)} − ({fr(r.Prevision_AR,7)})) / {fr(r.Sigma_ARCH,7)} ≈ **{fr(r.Z,4)}**. La division exprime la surprise en unités de volatilité prévue."
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=d.Target_Date,
            y=d.Z,
            marker_color=np.where(abs(d.Z) > 2, ROUGE, BLEU).tolist(),
            name="Résidu standardisé",
            hovertemplate="z = %{y:.4f}<extra></extra>",
        )
    )
    for h in (-2, 2):
        fig.add_hline(y=h, line_color=ROUGE, line_dash="dot", line_width=1)
    fig.add_trace(
        go.Scatter(
            x=[r.Target_Date],
            y=[r.Z],
            mode="markers",
            marker=dict(color=VERT, size=10),
            name="Cible sélectionnée",
            hovertemplate="%{y:.4f}<extra></extra>",
        )
    )
    tracer(fig, 310)
    st.caption(
        f"Les dates sont celles des réalisations. En rouge, {int((d.Z.abs()>2).sum())} erreurs dépassent deux écarts-types en valeur absolue. Ces repères descriptifs sont distincts de la VaR."
    )
    with st.expander("Contrôler les effets ARCH restants à 10 retards"):
        p = test_lm(d.Erreur_cible, 10)["p_value"]
        z = test_lm(d.Z, 10)["p_value"]
        st.write(
            f"Sur les mêmes 501 dates, le test ARCH-LM donne une p-value de {fr(p,5)} pour les erreurs brutes et de {fr(z,5)} après standardisation."
        )
        st.write(
            "Au seuil de 5 %, "
            + ("on rejette" if z < 0.05 else "on ne rejette pas")
            + " l’hypothèse d’absence d’effet ARCH sur la série standardisée. Ce contrôle isolé ne suffit pas à valider les prévisions."
        )
    exporter(
        d[["Date", "Target_Date", "Realise", "Prevision_AR", "Erreur_cible", "Sigma_ARCH", "Z"]],
        "B02_ARCH1_residus.csv",
    )


def afficher(fichier_train):
    train = lire(fichier_train)
    cle = "modele_arch1_local"
    ss = st.session_state
    source = train[["Date", "IWM_Close", "IWM_Return"]]
    if cle in ss and not source.equals(ss[cle][0]):
        ss.pop(cle)
    with st.container(border=True, key="graphique"):
        a, b = st.columns([2.25, 1], vertical_alignment="center")
        a.subheader("ARCH(1) · Prévoir la volatilité de la prochaine séance")
        a.caption("Essai pédagogique · Moyenne AR(10) · Train 2018–2022 · Validation 2023–2024")
        if b.button(
            "Entraîner ARCH(1)" if cle not in ss else "Réentraîner ARCH(1)",
            type="primary",
            width="stretch",
            icon=":material/play_arrow:",
        ):
            debut = perf_counter()
            m = entrainer(train)
            ss[cle] = (source.copy(), m, perf_counter() - debut)
        if cle not in ss:
            st.markdown(
                "À la clôture, l’AR(10) fournit une erreur de rendement. ARCH(1) utilise son carré pour prévoir la variance de la prochaine erreur."
            )
            st.latex(r"\sigma_{t+1|t}^2=\omega+\alpha\,\varepsilon_t^2")
            st.info(
                "L’entraînement reprend les 1 247 résidus du diagnostic sur Train. L’essai reste en mémoire pendant cette session et conserve les résultats RF + GARCH du backtest."
            )
            return
        _, m, duree = ss[cle]
        d = prevoir(m, train, lire(MARCHE))
        st.caption(
            f"Entraînement terminé en {fr(duree,3)} s · 1 247 résidus Train · 501 prévisions de validation · Backtest inchangé"
        )
        with st.expander(f"Comprendre les paramètres · ω = {fr(m.omega,9)} · α = {fr(m.alpha,6)}"):
            st.latex(r"\sigma_{t+1|t}^2=\omega+\alpha\,\varepsilon_t^2")
            st.markdown(
                f"**ω = {fr(m.omega,10)}** est la part fixe de la variance en rendement décimal au carré. Lorsque l’erreur vaut zéro, la volatilité prévue atteint son minimum de **{pct(np.sqrt(m.omega))}**."
            )
            st.markdown(
                f"**α = {fr(m.alpha,6)}** multiplie l’erreur au carré. Doubler l’erreur multiplie sa contribution à la variance par quatre."
            )
            st.write(
                "L’AR(10) est ajusté sur Train par moindres carrés. ARCH(1) estime ensuite ω et α par quasi-maximum de vraisemblance gaussienne sur 1 246 paires de résidus consécutifs. Les coefficients sont fixés avant la validation."
            )
            st.caption(
                "La référence Random Forest + ARCH(1) est disponible dans Volatilités. Elle conserve les prévisions enregistrées dans le D06."
            )
        vue = (
            st.segmented_control(
                "Explorer ARCH(1)",
                VUES,
                default=VUES[0],
                key="arch1_zone",
                label_visibility="collapsed",
            )
            or VUES[0]
        )
        if vue == VUES[1]:
            choc(m)
        else:
            i = choisir(d)
            if vue == VUES[0]:
                calcul(d, i, m)
            elif vue == VUES[2]:
                courbes(d, i)
            else:
                residus(d, i)
    if st.button("Retirer cet essai", key="retirer_arch1"):
        ss.pop(cle, None)
        st.rerun()

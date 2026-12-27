"""Exploration de la volatilité et lecture du fichier de risque RF + GARCH du D06."""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .commun import MARCHE, RISQUE, VERT, BLEU, ROUGE, lire, titre, cartes, fr, tracer, exporter
from .volatilite import HORIZONS, synthese, historique, glissantes, fenetre

TRAIN = "data/processed/econometric_splits/train.csv"
VUES = (
    "VaR et ES",
    "Calcul pas à pas",
    "Volatilité glissante",
    "Diagnostic de volatilité",
    "Modèles de volatilité",
    "Contrôles",
)
OR = "#B96A19"


def jour(date):
    return date.strftime("%d/%m/%Y")


def taux(x, k=2):
    return fr(x * 100, k) + " %"


def ligne(x, y, nom, couleur, largeur=1.7):
    return go.Scatter(
        x=x,
        y=100 * y,
        mode="lines",
        name=nom,
        line=dict(color=couleur, width=largeur),
        hovertemplate=nom + " · %{y:.4f} %<extra></extra>",
    )


def seuils(d):
    st.session_state.setdefault("risque_confiance", st.session_state.get("memo_confiance", 95))
    niveau = st.radio(
        key="risque_confiance",
        label="Niveau de confiance",
        options=[95, 99],
        format_func=lambda v: f"{v} %",
        horizontal=True,
    )
    st.session_state["memo_confiance"] = niveau
    var, es, dep = d[f"VaR_{niveau}"], d[f"ES_{niveau}"], d[f"Depassement_{niveau}"]
    cartes(
        ("Volatilité moyenne", taux(d.Sigma.mean()), "Prévision GARCH à une séance"),
        ("VaR moyenne", taux(var.mean()), f"Seuil de perte à {niveau} %", VERT),
        ("ES moyenne", taux(es.mean()), "Perte moyenne prévue au-delà de la VaR", BLEU),
        (
            "Dépassements",
            f"{int(dep.sum())} / {len(d)}",
            f"{taux(dep.mean())} observés · {fr(len(d)*(100-niveau)/100)} attendus",
        ),
    )
    with st.container(border=True, key="graphique"):
        st.subheader("Pertes observées et seuils de risque")
        fig = go.Figure()
        for y, nom, c in [(d.Perte, "Perte", "#91AABD"), (var, "VaR", VERT), (es, "ES", BLEU)]:
            fig.add_trace(ligne(d.Target_Date, y, nom, c, 1.2 if nom == "Perte" else 1.9))
        fig.add_trace(
            go.Scatter(
                x=d.Target_Date[dep],
                y=100 * d.Perte[dep],
                mode="markers",
                name="Dépassement",
                marker=dict(color=ROUGE, size=7),
                hovertemplate="%{y:.4f} %<extra></extra>",
            )
        )
        fig.update_yaxes(ticksuffix=" %")
        tracer(fig)
        st.caption(
            "Chaque point rouge correspond à une perte supérieure à la VaR prévue pour cette séance. Une perte négative indique un gain sur IWM."
        )
        if dep.any():
            i = (d.Perte - var).idxmax()
            st.markdown(
                f"**Plus grand dépassement le {jour(d.Target_Date[i])}** · Perte de {taux(d.Perte[i],4)} pour une VaR de {taux(var[i],4)} calculée à la clôture du {jour(d.Date[i])}."
            )
            st.button(
                "Revoir le calcul de volatilité après cette séance",
                on_click=ouvrir_calcul,
                args=(min(i + 1, len(d) - 1),),
                disabled=i == len(d) - 1,
            )
    st.caption(
        "Les seuils concernent le rendement logarithmique d’IWM. Le risque du portefeuille dépend aussi de l’exposition et des coûts. Le nombre de dépassements seul ne suffit pas à valider le modèle."
    )
    with st.expander("Journal des pertes et export"):
        choix = st.checkbox("Uniquement les dépassements", value=True)
        t = d[
            [
                "Date",
                "Target_Date",
                "Realise",
                "Perte",
                "Sigma",
                f"VaR_{niveau}",
                f"ES_{niveau}",
                f"Depassement_{niveau}",
            ]
        ].copy()
        t["Ecart_VaR"] = d.Perte - var
        if choix:
            t = t[dep]
        t = t.sort_values("Target_Date", ascending=False)
        v = t.copy()
        v["Date"] = v.Date.map(jour)
        v["Target_Date"] = v.Target_Date.map(jour)
        for c in v.columns[2:]:
            if not c.startswith("Depassement"):
                v[c] = v[c].map(lambda x: taux(x, 4))
        v.columns = [
            "Décision",
            "Cible",
            "Rendement",
            "Perte",
            "Sigma",
            f"VaR {niveau} %",
            f"ES {niveau} %",
            "Dépassement",
            "Perte − VaR",
        ]
        st.dataframe(v, hide_index=True, width="stretch")
        st.caption(
            f"{len(t)} séances · Le CSV conserve les rendements en décimal. Le filtre porte uniquement sur le journal et son export."
        )
        exporter(t, f"B02_pertes_{niveau}.csv")


def ouvrir_calcul(index):
    st.session_state["risque_vue"] = VUES[1]
    st.session_state["risque_index"] = index
    st.session_state["risque_taille"] = 20


def deplacer(index):
    st.session_state["risque_date"] = index


def selection(a):
    ss = st.session_state
    initial = (
        int(a.index[a.Date.eq("2024-12-18")][0]) if a.Date.eq("2024-12-18").any() else len(a) - 1
    )
    if "risque_date" not in ss:
        ss["risque_date"] = ss.get("risque_index", initial)
    if "risque_n" not in ss:
        ss["risque_n"] = ss.get("risque_taille", 20)
    with st.container(border=True, key="risque_sel"):
        g, m, b, c = st.columns([3, 2, 0.6, 0.6], vertical_alignment="bottom")
        i = g.selectbox(
            "Clôture étudiée → séance prévue",
            range(len(a)),
            key="risque_date",
            format_func=lambda i: jour(a.Date[i]) + " → " + jour(a.Target_Date[i]),
        )
        n = m.selectbox(
            "Fenêtre historique", HORIZONS, key="risque_n", format_func=lambda n: f"{n} séances"
        )
        b.button(
            "Préc.",
            help="Séance précédente",
            disabled=i == 0,
            on_click=deplacer,
            args=(i - 1,),
            width="stretch",
        )
        c.button(
            "Suiv.",
            help="Séance suivante",
            disabled=i == len(a) - 1,
            on_click=deplacer,
            args=(i + 1,),
            width="stretch",
        )
    ss["risque_index"] = i
    ss["risque_taille"] = n
    return i, n


def calcul(p, a, i, n):
    t = a.iloc[i]
    f, m, var = fenetre(p, t.Date, n)
    r = f.iloc[-1]
    cartes(
        (
            "Rendement du jour",
            taux(r.Rendement, 4),
            jour(t.Date),
            ROUGE if r.Rendement < 0 else VERT,
        ),
        ("Rendement moyen", taux(m, 4), f"{n} séances"),
        ("Variance", fr(var, 8), "Rendements en décimal au carré"),
        ("Volatilité historique", taux(np.sqrt(var), 4), "Écart-type journalier", VERT),
    )
    with st.container(border=True, key="graphique"):
        st.subheader("1 · Des clôtures au rendement")
        st.markdown(
            f"Le {jour(t.Date)}, IWM passe de **{fr(r.Precedente,4)} USD** à **{fr(r.IWM_Close,4)} USD** entre deux clôtures ajustées."
        )
        st.markdown(
            f"Rendement logarithmique = ln({fr(r.IWM_Close,4)} / {fr(r.Precedente,4)}) ≈ **{taux(r.Rendement,4)}**."
        )
        st.subheader("2 · Les écarts à la moyenne")
        st.caption(
            f"Du {jour(f.Date.iloc[0])} au {jour(t.Date)} inclus · {n+1} clôtures donnent {n} rendements. Survole une barre pour lire son écart à la moyenne."
        )
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=f.Date.dt.strftime("%d/%m/%Y"),
                y=f.Rendement * 100,
                customdata=f.Ecart * 100,
                marker_color=np.where(f.Rendement >= 0, VERT, ROUGE).tolist(),
                name="Rendement",
                hovertemplate="Rendement %{y:.4f} %<br>Écart %{customdata:.4f} pt<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=f.Date.dt.strftime("%d/%m/%Y"),
                y=[100 * m] * n,
                mode="lines",
                line=dict(color=BLEU, dash="dash", width=2),
                name=f"Moyenne · {taux(m,4)}",
                hovertemplate="Moyenne %{y:.4f} %<extra></extra>",
            )
        )
        fig.update_xaxes(
            type="category",
            tickmode="array",
            tickvals=f.Date.dt.strftime("%d/%m/%Y").iloc[:: max(1, n // 10)].tolist(),
            ticktext=f.Date.dt.strftime("%d/%m").iloc[:: max(1, n // 10)].tolist(),
        )
        fig.update_yaxes(ticksuffix=" %")
        tracer(fig, 260)
        j = f.Carre.idxmax()
        if var > 0:
            st.markdown(
                f"Le **{jour(f.Date[j])}**, le rendement de **{taux(f.Rendement[j],4)}** est le plus éloigné de la moyenne. Cette séance représente **{taux(f.Carre[j]/f.Carre.sum(),1)}** de la somme des écarts au carré."
            )
        st.subheader("3 · De la variance à la volatilité")
        st.write(
            f"On élève chaque écart à la moyenne au carré pour que les écarts positifs et négatifs s’additionnent. On divise leur somme par {n} − 1, car on a estimé la moyenne sur ces mêmes séances."
        )
        st.markdown(
            f"Variance ≈ {fr(f.Carre.sum(),10)} / {n-1} ≈ **{fr(var,10)}**  \nVolatilité = √variance ≈ {fr(np.sqrt(var),6)} = **{taux(np.sqrt(var),4)}**"
        )
        st.info(
            f"À la clôture du {jour(t.Date)}, la dispersion des {n} derniers rendements vaut {taux(np.sqrt(var),4)}. Pour le {jour(t.Target_Date)}, GARCH(1,1) prévoit une volatilité de {taux(t.Sigma,4)}. Le rendement de cette prochaine séance reste hors du calcul."
        )
    with st.expander(f"Vérifier les {n} rendements et exporter"):
        table = f.copy()
        table["Date"] = table.Date.map(jour)
        table.columns = [
            "Séance",
            "Cours précédent ($)",
            "Clôture ($)",
            "Rendement",
            "Écart",
            "Écart²",
        ]
        for col in table.columns[1:]:
            table[col] = table[col].map(lambda x: fr(x, 10 if col == "Écart²" else 6))
        st.caption("Rendements et écarts en décimal. Les calculs utilisent les valeurs complètes.")
        st.dataframe(table, hide_index=True, width="stretch")
        exporter(f, f"B02_fenetre_{n}_{t.Date:%Y%m%d}.csv")


def courbes(a, i, n):
    t = a.iloc[i]
    vol = a[f"Vol_{n}"]
    cartes(
        *[
            (
                f"Historique · {s} séances",
                taux(t[f"Vol_{s}"], 4),
                jour(t.Date),
                VERT if s == n else "#193750",
            )
            for s in HORIZONS
        ]
    )
    with st.container(border=True, key="graphique"):
        st.subheader("Rendements et volatilité à la clôture")
        opt, limite = st.columns([2, 1])
        autres = opt.multiselect(
            "Comparer avec d’autres fenêtres",
            [s for s in HORIZONS if s != n],
            default=[5 if n != 5 else 20],
            format_func=lambda s: f"{s} séances",
            key=f"comparaison_vol_{n}",
        )
        periode = limite.selectbox("Période affichée", ["Autour de la date", "Toute la validation"])
        garch = st.checkbox("Superposer la prévision GARCH pour la séance suivante", value=True)
        q = a if periode.startswith("Toute") else a.iloc[max(0, i - 40) : i + 16]
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.42, 0.58]
        )
        fig.add_trace(
            go.Bar(
                x=q.Date,
                y=q.Rendement * 100,
                marker_color=np.where(q.Rendement >= 0, "#3CA998", "#D76A77").tolist(),
                name="Rendement",
                showlegend=False,
                hovertemplate="Rendement %{y:.4f} %<extra></extra>",
            ),
            row=1,
            col=1,
        )
        for s, c in zip([n, *autres], [VERT, "#437BBA", OR, "#9F5186"]):
            fig.add_trace(
                ligne(q.Date, q[f"Vol_{s}"], f"{s} séances", c, 2.6 if s == n else 1.5),
                row=2,
                col=1,
            )
        if garch:
            courbe = ligne(q.Date, q.Sigma, "GARCH · séance suivante", BLEU, 1.8)
            courbe.line.dash = "dot"
            fig.add_trace(courbe, row=2, col=1)
        for ligne_no in [1, 2]:
            fig.add_vline(
                x=t.Date.to_pydatetime(),
                line_color="#193750",
                line_dash="dash",
                line_width=1.3,
                row=ligne_no,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=[t.Date],
                y=[100 * vol[i]],
                mode="markers",
                marker=dict(color=VERT, size=10, line=dict(color="white", width=1.5)),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(ticksuffix=" %", title_text="Rendement", row=1, col=1)
        fig.update_yaxes(ticksuffix=" %", title_text="Volatilité", rangemode="tozero", row=2, col=1)
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        if not periode.startswith("Toute"):
            fig.update_xaxes(
                tickmode="array",
                tickvals=q.Date.iloc[::8].tolist(),
                ticktext=q.Date.dt.strftime("%d/%m").iloc[::8].tolist(),
            )
        tracer(fig, 455)
        st.caption(
            f"Le trait vertical marque le {jour(t.Date)}. Chaque point utilise uniquement les données disponibles à sa date. Les jours à droite du trait montrent la suite observée."
        )
        if i:
            st.markdown(
                f"Sur **{n} séances**, la volatilité passe de **{taux(vol[i-1],4)}** le {jour(a.Date[i-1])} à **{taux(vol[i],4)}** le {jour(t.Date)}. La fenêtre avance d’une séance et remplace le rendement le plus ancien par celui du jour."
            )
        if garch:
            st.write(
                f"Le {jour(t.Date)}, GARCH prévoit {taux(t.Sigma,4)} pour le {jour(t.Target_Date)}. Changer la fenêtre historique conserve la prévision enregistrée."
            )
        st.caption(
            "Une fenêtre courte réagit davantage à l’arrivée ou à la sortie d’un rendement extrême. Une forte hausse peut aussi accroître la volatilité."
        )
        cols = ["Date", "Target_Date", "Rendement", *[f"Vol_{s}" for s in [n, *autres]]]
        if garch:
            cols.append("Sigma")
        st.caption(f"Export de la période affichée · {len(q)} décisions · Valeurs en décimal")
        exporter(q[cols], "B02_volatilites.csv")


def afficher():
    diagnostic = st.session_state.get("risque_vue") == VUES[3]
    titre(
        "03",
        "Risque",
        (
            "IWM · Diagnostic rétrospectif · Train et validation"
            if diagnostic
            else "IWM · Rendements logarithmiques et volatilité journalière · Validation 2023–2024"
        ),
    )
    st.html(
        "<style>.st-key-risque_sel {background:white;border-radius:12px} @media(max-width:600px){.st-key-risque_vue button p,.st-key-arch_analyse button p,.st-key-arch1_zone button p{font-size:12px!important}.st-key-arch_analyse button{padding-inline:6px!important}.ql-kpi strong{font-size:19px}}</style>"
    )
    if st.session_state.get("risque_vue") is None:
        st.session_state["risque_vue"] = VUES[0]
    vue = st.segmented_control(
        "Vue du risque", VUES, key="risque_vue", label_visibility="collapsed"
    )
    if vue == VUES[5]:
        from .vue_garch import controles

        with st.container(border=True, key="graphique"):
            controles()
        return
    if vue == VUES[4]:
        choix = st.radio("Modèle de volatilité", ["GARCH(1,1)", "ARCH(1)"], horizontal=True)
        if choix == "GARCH(1,1)":
            from .vue_garch import atelier

            with st.container(border=True, key="graphique"):
                atelier(TRAIN)
            return
        from .vue_arch_un import afficher as atelier_arch

        atelier_arch(TRAIN)
        return
    if vue == VUES[3]:
        from .vue_diagnostic_arch import afficher as diagnostic_arch

        diagnostic_arch(TRAIN)
        return
    v = lire(MARCHE)
    d = synthese(v, lire(RISQUE))
    if not vue or vue == VUES[0]:
        seuils(d)
        return
    p = historique(lire(TRAIN), v)
    a = glissantes(p, d)
    i, n = selection(a)
    if vue == VUES[1]:
        calcul(p, a, i, n)
    else:
        courbes(a, i, n)
    st.caption(
        "Contrôle sur 501 décisions · La volatilité à 20 séances reproduit IWM_Vol_20 du D06 à 10⁻¹⁰ près. Les premières fenêtres utilisent les clôtures déjà disponibles de 2022."
    )

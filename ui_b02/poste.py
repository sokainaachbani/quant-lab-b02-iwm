"""Stratégie sur Validation et comparaison des backtests figés."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from src.strategy import generate_signal, calculate_target_weight
from src.backtest import order_size
from .commun import BT, MARCHE, VERT, BLEU, ROUGE, lire, fr, pct, cartes, tracer, exporter, titre
from .moteur import simuler_validation, stats, RF, ML, G, A
from .comparaison import calendrier
from .benchmark import en_memoire

SS = st.session_state
JOURNAL = BT + "journal_costs_validation.csv"


def usd(v):
    return fr(v) + " USD"


def jour(d):
    return d.strftime("%d/%m/%Y")


def pourcent(x):
    return fr(100 * x) + " %"


def onglet(options, cle):
    return (
        st.segmented_control(
            "Affichage", options, key=cle, default=options[0], label_visibility="collapsed"
        )
        or options[0]
    )


def position(j):
    g = j[
        [
            "Date",
            "Target_Date",
            "Signal",
            "Weight_t",
            "Target_Weight",
            "Exposure_Open",
            "Exposure_Close",
            "Sigma",
        ]
    ].copy()
    g["Plafond"] = np.minimum(1, 0.15 / (g.Sigma * np.sqrt(252)))
    fig = go.Figure()
    for n, champ, c in [
        ("Plafond de risque", "Plafond", BLEU),
        ("Poids cible", "Target_Weight", VERT),
        ("Exposition à l’ouverture", "Exposure_Open", "#C27B26"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=g.Date,
                y=100 * g[champ],
                name=n,
                mode="lines",
                line=dict(color=c, width=1.8, dash="dot" if champ == "Exposure_Open" else "solid"),
            )
        )
    fig.update_yaxes(ticksuffix=" %", range=[-2, 104])
    tracer(fig, 290)
    st.caption(
        "Dates de décision · Exposition mesurée à l’ouverture suivante. Le prix d’ouverture peut modifier le poids d’une position conservée."
    )
    return g


def journal(j, nom, filtrer=True):
    q = j.copy()
    if filtrer:
        a, b, c = st.columns(3)
        choix = a.selectbox(
            "Opérations",
            ["Toutes", "Transactions", "Achats", "Ventes", "Sans transaction"],
            key=nom + "op",
        )
        an = b.selectbox(
            "Année cible",
            ["Toutes"] + sorted(q.Target_Date.dt.year.unique().tolist()),
            key=nom + "an",
        )
        reg = c.selectbox("Volatilité", ["Toutes", "Forte", "Faible"], key=nom + "reg")
        if choix == "Transactions":
            q = q[q.Quantity != 0]
        if choix == "Achats":
            q = q[q.Quantity > 0]
        if choix == "Ventes":
            q = q[q.Quantity < 0]
        if choix == "Sans transaction":
            q = q[q.Quantity == 0]
        if an != "Toutes":
            q = q[q.Target_Date.dt.year == an]
        if reg != "Toutes":
            q = q[q.Regime == ("High" if reg == "Forte" else "Low")]
    if q.empty:
        st.info("Aucune opération pour cette sélection.")
        return
    st.caption(
        f"{len(q)} séances · {int((q.Quantity!=0).sum())} transactions · {usd(q.Total_Cost.sum())} de coûts. L’export conserve toutes les colonnes de la sélection."
    )
    vue = (
        q[
            [
                "Date",
                "Target_Date",
                "Signal",
                "Quantity",
                "Shares",
                "Open_t1",
                "Total_Cost",
                "Cash",
                "Net_PnL",
                "Equity",
                "Reason",
            ]
        ]
        .iloc[::-1]
        .copy()
    )
    vue.columns = [
        "Décision",
        "Exécution",
        "Signal",
        "Variation",
        "Parts",
        "Ouverture $",
        "Coûts $",
        "Liquidités $",
        "Résultat $",
        "Capital $",
        "Motif",
    ]
    for c in ["Décision", "Exécution"]:
        vue[c] = vue[c].map(jour)
    st.dataframe(
        vue.round(2), hide_index=True, width="stretch", height=min(425, len(vue) * 36 + 42)
    )
    exporter(q, nom + ".csv")


def exploration(mult):
    base = calendrier(lire(MARCHE))
    mem = {k: v["previsions"] for k, v in en_memoire(SS, base).items()}
    a, b = st.columns(2)
    noms = [RF] + [n for n in ML.values() if n != RF] + list(mem)
    modele = a.selectbox("Prévision du rendement", noms, key="modele_portefeuille")
    risque = b.selectbox(
        "Volatilité", [G, A] if modele not in mem else [G], key="risque_portefeuille"
    )
    if modele in mem:
        st.caption(
            "Essai de session · Les prévisions de l’essai sont associées au risque RF + GARCH de référence."
        )
    else:
        st.caption(
            "Simulation exploratoire sur les prévisions enregistrées. La règle de gestion et le portefeuille de référence restent inchangés."
        )
    j = simuler_validation(modele, risque, mult, mem)
    return j, modele + " + " + risque


def strategie():
    titre(
        "04", "Stratégie", "IWM · Décision à la clôture · Exécution simulée à l’ouverture suivante"
    )
    zone = onglet(
        ["Décision", "Règles et simulateur", "Exposition", "Journal", "Autre modèle"], "strat_nav"
    )
    if zone == "Autre modèle":
        j, nom = exploration(1)
        st.markdown("**" + nom + "**")
        resume(j)
        journal(j, "essai_strategie")
        return
    j = simuler_validation()
    if zone == "Journal":
        journal(j, "signaux_D06")
        return
    if zone == "Exposition":
        cartes(
            ("Exposition moyenne", pourcent(j.Exposure_Open.mean()), "Après ouverture"),
            ("Maximum", pourcent(j.Exposure_Open.max()), "Après ouverture"),
            ("En liquidités", str(int((j.Shares == 0).sum())), "Clôtures sans position"),
            ("Réductions", str(int((j.Signal == "REDUCE").sum())), "Ordres de réduction"),
        )
        with st.container(border=True, key="graphique"):
            st.subheader("Exposition et plafond GARCH")
            exporter(position(j), "B02_exposition.csv")
        return
    if zone == "Règles et simulateur":
        with st.container(border=True, key="graphique"):
            st.subheader("Tester un signal · Portefeuille fictif")
            a, b, c = st.columns(3)
            mu = a.number_input(
                "Rendement simple prévu (%)", -50.0, 50.0, 0.30, 0.05, format="%.3f"
            )
            sigma = b.number_input("Volatilité journalière (%)", 0.01, 50.0, 1.4, 0.1)
            poids = c.slider("Exposition actuelle (%)", 0, 100, 0)
            r = generate_signal(mu / 100, sigma / 100, poids / 100)
            cartes(
                ("Signal", r["Signal"], "Aucun ordre transmis", VERT),
                ("Plafond", pourcent(r["Risk_Weight"]), "Cible annuelle de 15 %"),
                ("Poids cible", pourcent(r["Target_Weight"]), "Sans levier"),
                ("Écart", fr(100 * r["Target_Weight"] - poids) + " pts", "Cible − exposition"),
            )
            st.info(r["Reason"])
            st.markdown("**Règles par ordre de priorité**")
            st.table(
                pd.DataFrame(
                    {
                        "Condition": [
                            "Position et prévision ≤ 0",
                            "Poids supérieur au plafond",
                            "Liquidités et prévision > 0,20 %",
                            "Position, prévision > 0,20 % et marge ≥ 5 points",
                            "Autre position existante",
                            "Autre cas",
                        ],
                        "Signal": ["SELL", "REDUCE", "BUY", "BUY", "HOLD", "CASH"],
                        "Objectif": [
                            "Tout vendre",
                            "Revenir au plafond",
                            "Entrer",
                            "Renforcer",
                            "Conserver",
                            "Rester liquide",
                        ],
                    }
                )
            )
            st.caption(
                "Plafond = min(100 %, 15 % / (σ × √252)). Les parts sont entières. À chaque achat ou vente, frais de 0,05 % et glissement de 0,05 %. Ce simulateur ne change aucun paramètre."
            )
        return
    a, b = st.columns([1, 2])
    sig = a.selectbox("Signal", ["Tous", "BUY", "SELL", "REDUCE", "CASH", "HOLD"])
    choix = j.index[j.Signal == sig].tolist() if sig != "Tous" else j.index.tolist()
    i = b.selectbox(
        "Date de décision",
        choix,
        index=choix.index(j.index[j.Signal == "BUY"][0]) if sig == "Tous" else 0,
        format_func=lambda i: jour(j.Date[i]) + " → " + jour(j.Target_Date[i]),
    )
    r = j.loc[i]
    cartes(
        ("Signal", r.Signal, "Après clôture", VERT),
        ("Prévision RF", fr(100 * r.Prevision_simple, 4) + " %", "Rendement simple"),
        ("Volatilité GARCH", fr(100 * r.Sigma, 4) + " %", "Pour la prochaine séance"),
        ("Poids cible", pourcent(r.Target_Weight), "Avant arrondi"),
    )
    with st.container(border=True, key="graphique"):
        st.subheader("Décision du " + jour(r.Date))
        st.markdown("**" + r.Reason + "**")
        st.write(
            f"Exposition actuelle de {pourcent(r.Weight_t)} · Plafond GARCH de {pourcent(calculate_target_weight(r.Sigma))} · Seuil d’entrée strict de 0,20 %"
        )
        cash, parts = (100000.0, 0) if i == 0 else (j.Cash.iloc[i - 1], int(j.Shares.iloc[i - 1]))
        prix = lire(MARCHE).set_index("Date").IWM_Close[r.Date]
        delta = order_size(r.Signal, r.Target_Weight, cash, parts, prix, 0.001)
        st.caption(
            f"Estimation à la clôture de {fr(prix)} USD · {parts+delta} parts cibles pour {parts} détenues. La quantité définitive dépend de l’ouverture."
        )
        st.divider()
        st.subheader("Exécution simulée du " + jour(r.Target_Date))
        st.write(
            f"{r.Trade} · Variation {r.Quantity:+.0f} parts · Position {r.Shares:.0f} parts · Ouverture {fr(r.Open_t1)} USD · Coûts {usd(r.Total_Cost)}"
        )
        cartes(
            ("Nuit", usd(r.PnL_Overnight), "Ancienne position"),
            ("Séance", usd(r.PnL_Intraday), "Après exécution"),
            ("Résultat net", usd(r.Net_PnL), "Après coûts", VERT if r.Net_PnL >= 0 else ROUGE),
            ("Capital", usd(r.Equity), "À la clôture"),
        )
        exporter(j.loc[[i]], "B02_decision.csv")


def resume(j):
    m = stats(j)
    cartes(
        (
            "Rendement net",
            pct(j.Equity.iloc[-1] / 100000 - 1),
            usd(j.Equity.iloc[-1]) + " en clôture",
            VERT if j.Equity.iloc[-1] >= 100000 else ROUGE,
        ),
        ("Drawdown maximal", fr(m["Max_Drawdown_Pct"]) + " %", "Depuis le sommet", ROUGE),
        ("Transactions", str(int(m["Transactions"])), usd(m["Total_Cost_USD"]) + " de coûts"),
        (
            "Exposition moyenne",
            fr(m["Avg_Exposure_Pct"]) + " %",
            "Turnover cumulé · " + fr(m["Turnover"]) + " ×",
        ),
    )


def backtest():
    from . import evaluation_b02 as ev

    titre("05", "Backtest", "IWM · Capital initial de 100 000 USD · Ordres simulés à l’ouverture suivante")
    periode = st.segmented_control(
        "Échantillon", ["Validation", "Test", "Validation / Test"],
        key="bt_periode", default="Validation"
    ) or "Validation"
    test = periode == "Test"
    if periode != "Validation":
        ref = ev.scenarios()
        p = ev.protocole()
        st.caption(f"Test du {jour(pd.Timestamp(p['premiere_decision']))} au {jour(pd.Timestamp(p['derniere_cloture']))} · {p['observations']} décisions · {p['version']} · Paramètres gelés, sans réentraînement.")
    else:
        ref = lire(JOURNAL)
        st.caption("Validation 2023–2024 · 501 décisions · Les essais locaux restent limités à cette période.")
    mult = st.radio(
        "Scénario de coûts",
        [1, 2],
        format_func=lambda x: "0,10 % par côté" if x == 1 else "0,20 % par côté",
        horizontal=True,
    )
    if periode == "Validation / Test":
        ev.comparer(ref, mult)
        return
    options = ["Capital", "Performance", "Régimes B02", "Coûts", "Transactions"]
    if not test:
        options.append("Autre modèle")
    vue = onglet(options, "bt_test_nav" if test else "bt_nav")
    g = ref[ref.Cost_x == mult]
    nom = "RF + GARCH"
    j = g[g.Strategy == nom].reset_index(drop=True) if test else simuler_validation(mult=mult)
    if vue == "Autre modèle":
        j, nom = exploration(mult)
    resume(j)
    series = {
        nom: j,
        **{n: g[g.Strategy == n].sort_values("Target_Date") for n in ("Buy & Hold", "Cash")},
    }
    with st.container(border=True, key="graphique"):
        if vue == "Transactions":
            journal(j, f"B02_{periode}_transactions_x{mult}")
            return
        if vue == "Coûts":
            st.subheader("Impact du doublement des coûts")
            if test:
                q = ev.couts_test(ref)
            else:
                q = lire(BT + "cost_sensitivity_validation.csv")
                q = q[q.Regime == "Global"].copy()
            st.caption(
                "Les prévisions et les seuils de décision sont fixes. Les parts exécutées sont recalculées selon le coût."
            )
            v = q.loc[
                :,
                [
                    "Strategy",
                    "Cost_x",
                    "Transactions",
                    "Fees_USD",
                    "Slippage_USD",
                    "Total_Cost_USD",
                    "Cumulative_Return_Pct",
                    "Delta_pp",
                ],
            ]
            v.columns = [
                "Stratégie",
                "Coûts ×",
                "Opérations",
                "Frais $",
                "Glissement $",
                "Total $",
                "Net %",
                "Écart (pts)",
            ]
            st.dataframe(v.round(3), hide_index=True, width="stretch")
            st.info(
                f"Le scénario sélectionné inclut {usd(j.Fees.sum())} de frais et {usd(j.Slippage.sum())} de glissement pour RF + GARCH."
            )
            exporter(q, f"B02_{periode}_sensibilite.csv")
            return
        if vue in ("Capital", "Autre modèle"):
            mode = st.selectbox(
                "Évolution du portefeuille",
                ["Capital net (USD)", "Drawdown (%)", "Rendements mensuels (%)"],
            )
            fig = go.Figure()
            for (n, k), c in zip(series.items(), [VERT, BLEU, "#8599AC"]):
                if mode.startswith("Rendements"):
                    m = (1 + k.Net_Return).groupby(k.Target_Date.dt.to_period("M")).prod() - 1
                    fig.add_bar(x=m.index.to_timestamp(), y=m * 100, name=n, marker_color=c)
                else:
                    y = (
                        [100000, *k.Equity]
                        if mode.startswith("Capital")
                        else [0, *(100 * k.Drawdown)]
                    )
                    fig.add_scatter(
                        x=[k.Date.iloc[0], *k.Target_Date], y=y, name=n, line_color=c, mode="lines"
                    )
            fig.update_yaxes(ticksuffix=" $" if mode.startswith("Capital") else " %")
            tracer(fig, 315)
            if vue == "Capital":
                st.caption(
                    f"Courbes nettes sur les {len(j)} séances. Le filtre ci-dessous porte sur la comparaison des régimes."
                )
                regime = st.radio(
                    "Comparaison par régime", ["Global", "High", "Low"], horizontal=True
                )
            else:
                regime = "Global"
        elif vue == "Régimes B02":
            st.subheader("Turbulence et rotation du portefeuille")
            st.caption(
                "Les régimes reposent sur la volatilité à 20 séances à la décision et la médiane de Train. Les rendements de chaque régime sont composés séparément. Les deux pourcentages ne s’additionnent pas."
            )
            if test:
                st.caption(f"Seuil de forte volatilité · écart-type sur 20 séances supérieur à {fr(100*p['seuil_regime_train'],4)} % à la clôture, seuil fixé sur Train.")
            regime = "Tous"
        else:
            st.subheader("Indicateurs nets et stabilité par année")
            an = st.radio("Année cible", ["Toutes", *sorted(j.Target_Date.dt.year.unique().tolist())], horizontal=True)
            if an != "Toutes":
                series = {n: k[k.Target_Date.dt.year == an] for n, k in series.items()}
            regime = "Global"
        rows = []
        for r in (["High", "Low"] if regime == "Tous" else [regime]):
            for n, k in series.items():
                rows.append(
                    {
                        "Stratégie": n,
                        "Régime": {"High": "Forte", "Low": "Faible", "Global": "Global"}[r],
                        **stats(k, r),
                    }
                )
        tab = pd.DataFrame(rows)
        if vue == "Régimes B02":
            forte, faible = [stats(j, r) for r in ("High", "Low")]
            st.markdown(
                f"**Rotation moyenne par séance** · Forte volatilité **{fr(forte['Avg_Daily_Turnover_Pct'])} %** "
                f"contre **{fr(faible['Avg_Daily_Turnover_Pct'])} %** en faible volatilité. "
                "C’est le montant échangé rapporté au capital avant transaction, y compris les jours sans ordre."
            )
            fig = go.Figure()
            for n, c in zip(series, [VERT, BLEU, "#8599AC"]):
                s = tab[tab["Stratégie"] == n]
                fig.add_bar(name=n, x=s["Régime"], y=s.Cumulative_Return_Pct, marker_color=c,
                            text=[fr(v)+" %" for v in s.Cumulative_Return_Pct],
                            textposition="outside",cliponaxis=False)
            fig.update_yaxes(title="Rendement net cumulé")
            fig.update_layout(
                height=255,
                margin=dict(l=10, r=10, t=20, b=15),
                legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                template="plotly_white",
            )
            fig.update_yaxes(ticksuffix=" %")
            st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})
        table = tab.rename(
            columns={
                "Cumulative_Return_Pct": "Net %",
                "Annualized_Return_Pct": "Annuel %",
                "Annualized_Volatility_Pct": "Vol. ann. %",
                "Max_Drawdown_Pct": "Drawdown %",
                "Total_Cost_USD": "Coûts $",
                "Transactions": "Ordres",
                "Sessions": "Séances",
                "Worst_Day_Return_Pct": "Pire jour %",
                "Net_Profit_USD": "Résultat net ($)",
                "Fees_USD": "Frais ($)",
                "Slippage_USD": "Glissement ($)",
                "Avg_Daily_Turnover_Pct": "Rotation moyenne par séance (%)",
                "Avg_Exposure_Pct": "Exposition moyenne (%)",
                "VaR_95_Pct": "VaR historique à 95 % (%)",
                "VaR_99_Pct": "VaR historique à 99 % (%)",
                "ES_95_Pct": "ES historique à 95 % (%)",
                "ES_99_Pct": "ES historique à 99 % (%)",
            }
        )
        if vue == "Performance":
            st.dataframe(
                table.set_index("Stratégie")
                .drop(columns="Régime")
                .T.round(4)
                .apply(lambda col: col.map(lambda x: "—" if pd.isna(x) else fr(x, 4))),
                width="stretch",
                height=515,
            )
        else:
            st.dataframe(
                table[
                    [
                        "Stratégie",
                        "Régime",
                        "Séances",
                        "Net %",
                        "Sharpe",
                        "Drawdown %",
                        "Rotation moyenne par séance (%)",
                        "Coûts $",
                        "Ordres",
                    ]
                ].round(3).assign(
                    Sharpe=table.Sharpe.map(lambda x: "—" if pd.isna(x) else fr(x, 3))
                ),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Sharpe et volatilité annualisés sur 252 séances · Taux sans risque nul · Rotation en pourcentage du capital par séance. Le Sharpe est indéfini si la volatilité est nulle. Les cartes couvrent toute la période sélectionnée."
        )
        if vue in ("Capital", "Autre modèle"):
            exporter(j.assign(Strategie=nom, Multiplicateur=mult), f"B02_{periode}_portefeuille_x{mult}.csv")
        else:
            exporter(tab, f"B02_{periode}_bilan_x{mult}.csv")
        if test and vue == "Régimes B02":
            ev.diagnostic()

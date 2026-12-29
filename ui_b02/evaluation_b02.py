"""Évaluation figée. Seuls les exports du backtest sont lus, sans ajuster un modèle."""

import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from .commun import RACINE, BT, lire, fr, pct, cartes, exporter, VERT, BLEU, ROUGE
from .moteur import stats

DOSSIER = "reports/backtest_test/"
RF = "RF + GARCH"
NOMS = (RF, "Buy & Hold", "Cash")


def protocole():
    return json.loads((RACINE / DOSSIER / "protocole.json").read_text(encoding="utf-8-sig"))


def scenarios():
    df = lire(DOSSIER + "journaux_scenarios_test.csv").rename(
        columns={"Strategie": "Strategy", "Cout_x": "Cost_x"}
    )
    p = protocole()
    n = p["observations"]
    attendu = {(s, m) for s in NOMS for m in (1, 2)}
    groupes = df.groupby(["Strategy", "Cost_x"])
    if set(groupes.groups) != attendu or len(df) != n * 6:
        raise ValueError("Les six scénarios du Test sont incomplets.")
    calendrier = lire(DOSSIER + "backtest_test.csv")
    if (
        len(calendrier) != n
        or not calendrier.Date.is_monotonic_increasing
        or not calendrier.Date.is_unique
        or not (calendrier.Date < calendrier.Target_Date).all()
        or not np.array_equal(calendrier.Target_Date.iloc[:-1], calendrier.Date.iloc[1:])
        or not calendrier.Regime.isin(["High", "Low"]).all()
        or str(calendrier.Date.iloc[0].date()) != p["premiere_decision"]
        or str(calendrier.Target_Date.iloc[-1].date()) != p["derniere_cloture"]
    ):
        raise ValueError("Chronologie du Test incompatible avec le protocole.")
    for (s, m), j in groupes:
        cols = ["Date", "Target_Date", "Regime"]
        if (
            not j[cols].reset_index(drop=True).equals(calendrier[cols])
            or not np.allclose(
                j.Equity, p["capital_initial"] + j.Net_PnL.cumsum(), rtol=0, atol=1e-5
            )
            or not np.allclose(j.Total_Cost, j.Notional * 0.001 * m, atol=1e-6)
            or not np.allclose(
                j.Equity, p["capital_initial"] * (1 + j.Net_Return).cumprod(), rtol=0, atol=1e-5
            )
        ):
            raise ValueError(f"Journal Test incohérent pour {s} ×{m}.")
    return df


def couts_test(df):
    q = pd.DataFrame(
        [
            dict(Strategy=s, Cost_x=m, **stats(j))
            for (s, m), j in df.groupby(["Strategy", "Cost_x"], sort=False)
        ]
    )
    reference = q[q.Cost_x == 1].set_index("Strategy").Cumulative_Return_Pct
    q["Delta_pp"] = q.Cumulative_Return_Pct - q.Strategy.map(reference)
    return q


def comparer(df, mult):
    rows = []
    for nom, base in [("Validation", lire(BT + "journal_costs_validation.csv")), ("Test", df)]:
        for s in NOMS:
            j = base[(base.Strategy == s) & (base.Cost_x == mult)]
            m = stats(j)
            rows.append(
                {
                    "Période": nom,
                    "Stratégie": s,
                    "Séances": len(j),
                    "Net %": m["Cumulative_Return_Pct"],
                    "Annualisé %": m["Annualized_Return_Pct"],
                    "Drawdown %": m["Max_Drawdown_Pct"],
                    "Sharpe": m["Sharpe"],
                    "Rotation / jour %": m["Avg_Daily_Turnover_Pct"],
                    "Transactions": m["Transactions"],
                    "Coûts USD": m["Total_Cost_USD"],
                }
            )
    t = pd.DataFrame(rows)
    a, b = t[t["Stratégie"] == RF].to_dict("records")
    cartes(
        *[
            (f"{r['Période']} · net", pct(r["Net %"] / 100), f"{r['Séances']} décisions", c)
            for r, c in ((a, BLEU), (b, VERT))
        ],
        ("Test · drawdown", fr(b["Drawdown %"]) + " %", "Recul maximal", ROUGE),
        ("Test · rotation", fr(b["Rotation / jour %"]) + " %", "Du capital par séance"),
    )
    with st.container(border=True):
        st.subheader("RF + GARCH · La stratégie tient-elle hors échantillon ?")
        st.caption(
            "Deux simulations indépendantes de 100 000 USD. Les périodes ont des durées différentes. Compare aussi les rendements annualisés."
        )
        g = go.Figure()
        for r, c in ((a, BLEU), (b, VERT)):
            v = [r[k] for k in ("Annualisé %", "Drawdown %", "Rotation / jour %")]
            g.add_bar(
                name=r["Période"],
                x=["Rendement annualisé", "Drawdown maximal", "Rotation par séance"],
                y=v,
                marker_color=c,
                text=[fr(x) + " %" for x in v],
                textposition="outside",
                cliponaxis=False,
            )
        g.update_layout(
            template="plotly_white",
            height=275,
            margin=dict(l=10, r=10, t=45, b=15),
            legend=dict(orientation="h", y=1.23),
            separators=", ",
        )
        g.update_yaxes(
            ticksuffix=" %",
            rangemode="tozero",
            range=[
                min(a["Drawdown %"], b["Drawdown %"]) * 1.3,
                1.3
                * max(
                    a["Annualisé %"],
                    b["Annualisé %"],
                    a["Rotation / jour %"],
                    b["Rotation / jour %"],
                ),
            ],
        )
        st.plotly_chart(g, theme=None, width="stretch")
        st.dataframe(t.round(3), hide_index=True, width="stretch")
        st.caption(
            "Sharpe annualisé sur 252 séances avec un taux sans risque nul. Indéfini pour Cash. Le Test conserve les paramètres gelés et exclut les essais locaux."
        )
        exporter(t, f"B02_validation_test_x{mult}.csv")


def scores():
    d = lire(DOSSIER + "backtest_test.csv")
    observe = np.log(d.Close_t1 / d.Close_t)
    if not np.isfinite(observe).all() or not np.isfinite(d.Prevision).all():
        raise ValueError("Prévision ou réalisation invalide.")
    t = d.assign(
        Observe=observe,
        Erreur_RF=(observe - d.Prevision).abs(),
        Erreur_zero=observe.abs(),
        Sens=np.sign(observe) == np.sign(d.Prevision),
    )
    return pd.DataFrame(
        [
            {
                "Régime": nom,
                "Séances": len(k),
                "MAE RF": k.Erreur_RF.mean(),
                "MAE rendement nul": k.Erreur_zero.mean(),
                "Sens correct %": 100 * k.Sens.mean(),
            }
            for nom, k in [
                ("Global", t),
                ("Forte", t[t.Regime == "High"]),
                ("Faible", t[t.Regime == "Low"]),
            ]
        ]
    )


def diagnostic():
    st.subheader("Le rendement était-il prévisible ?")
    st.caption(
        "Test · Rendement logarithmique de clôture à clôture. La MAE est en décimal. Plus elle est faible, mieux c’est."
    )
    t = scores()
    st.dataframe(
        t.round({"MAE RF": 7, "MAE rendement nul": 7, "Sens correct %": 2}),
        hide_index=True,
        width="stretch",
    )
    if t.iloc[0]["MAE RF"] >= t.iloc[0]["MAE rendement nul"]:
        st.info(
            "Sur le Test complet, le RF ne réduit pas la MAE face à une prévision nulle. Un gain du portefeuille ne suffit donc pas à prouver un avantage prédictif."
        )
    st.caption(
        "La stratégie entre au plus tôt à l’ouverture suivante. Une nouvelle position ne capte pas le mouvement de la nuit précédente."
    )

"""Données et composants partagés. Ne charge ni les modèles ni le jeu Test."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent
MARCHE = "data/processed/econometric_splits/validation.csv"
RISQUE = "reports/risk_ml/B02_RF_GARCH_validation.csv"
BT = "reports/backtest/"
VERT, BLEU, ROUGE = "#008575", "#625BD4", "#C54959"


@st.cache_data(show_spinner=False)
def lire(fichier):
    table = pd.read_csv(RACINE / fichier)
    for champ in ("Date", "Target_Date"):
        if champ in table:
            table[champ] = pd.to_datetime(table[champ], errors="raise")
    if table.empty:
        raise ValueError(f"{fichier} est vide.")
    return table


def titre(numero, nom, detail, badge="Mode démo"):
    st.html(
        f'<div class="ql-bar"><b>QUANT LAB &nbsp; / &nbsp; B02 &nbsp; / &nbsp; {numero}</b>'
        f"<span>● &nbsp; {escape(badge)}</span></div>"
        f'<div class="ql-head">{escape(nom)}</div><div class="ql-sub">{escape(detail)}</div>'
    )


def fr(x, n=2):
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def pct(x):
    return ("+" if x > 0 else "") + fr(100 * x) + " %"


def cartes(*valeurs):
    html = ""
    for libelle, valeur, detail, *couleur in valeurs:
        teinte = couleur[0] if couleur else "#142944"
        html += (
            f'<div class="ql-kpi"><label>{escape(libelle)}</label>'
            f'<strong style="color:{teinte}">{escape(valeur)}</strong>'
            f"<small>{escape(detail)}</small></div>"
        )
    st.html(f'<div class="ql-kpis">{html}</div>')


def tracer(fig, hauteur=335):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial", color="#526980", size=12),
        height=hauteur,
        margin=dict(l=8, r=14, t=12, b=5),
        hovermode="x unified",
        separators=", ",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, tickformat="%m/%Y", hoverformat="%d/%m/%Y")
    fig.update_yaxes(gridcolor="#e7edf2", zerolinecolor="#c6d1de", automargin=True)
    st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        config={"displaylogo": False, "displayModeBar": "hover", "locale": "fr"},
    )


def exporter(df, nom):
    st.download_button(
        "Exporter le CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name=nom,
        mime="text/csv",
        icon=":material/download:",
    )

"""Point d'entrée du D07. Depuis la racine : python -m streamlit run app.py"""

import streamlit as st

from ui_b02 import marche, validation, vue_paper
from ui_b02.commun import DOSSIER, lire

st.set_page_config(page_title="Quant Lab · B02", layout="wide", initial_sidebar_state="expanded")
st.html("<style>" + (DOSSIER / "style.css").read_text(encoding="utf-8") + "</style>")

# Chaque bouton associe une vue à une fonction. Un seul écran est calculé à la fois.
pages = {
    "Marché": ("candlestick_chart", marche.afficher),
    "Modèles": ("science", validation.modeles),
    "Risque": ("shield", validation.risque),
    "Stratégie": ("account_tree", validation.strategie),
    "Backtest": ("query_stats", validation.backtest),
    "Paper trading": ("sensors", vue_paper.afficher),
}
if "page" not in st.session_state:
    st.session_state.page = "Marché"


def ouvrir(nom):
    st.session_state.page = nom


with st.sidebar:
    st.html((DOSSIER / "marque.html").read_text(encoding="utf-8"))
    st.caption("ESPACE DE TRAVAIL")
    for nom, (icone, _) in pages.items():
        st.button(
            nom,
            icon=f":material/{icone}:",
            on_click=ouvrir,
            args=(nom,),
            type="primary" if nom == st.session_state.page else "secondary",
            width="stretch",
        )
    st.divider()
    st.caption("SOURCE DES DONNÉES")
    if st.session_state.page == "Marché":
        marche.choisir_periode()
    elif st.session_state.page == "Paper trading":
        st.markdown("**Portefeuille fictif**  \nDémo · D08 · Prévision")
    elif st.session_state.page == "Backtest":
        st.markdown("**Validation et Test**  \nCSV locaux · Hors ligne")
    elif (
        st.session_state.page == "Risque"
        and st.session_state.get("risque_vue") == "Diagnostic de volatilité"
    ):
        periode = st.session_state.get("arch_periode", "Train · 2018–2022")
        st.markdown(f"**{periode}**  \nCSV locaux · Hors ligne")
    else:
        st.markdown("**Validation 2023–2024**  \nCSV locaux · Hors ligne")
    if st.button("Relire les CSV", icon=":material/refresh:", width="stretch"):
        lire.clear()
        for cle in ("refit_garch", "paper_rf", "paper_cours", "apercu_yahoo_b02"):
            st.session_state.pop(cle, None)
        st.session_state.pop("nouveaux_cours", None)
        st.toast("Cache vidé. Lecture des fichiers locaux.")

try:
    pages[st.session_state.page][1]()
    noms = list(pages)
    i = noms.index(st.session_state.page)
    st.divider()
    a, b = st.columns(2)
    if i:
        a.button("← " + noms[i - 1], key="precedent", on_click=ouvrir, args=(noms[i - 1],))
    if i + 1 < len(noms):
        b.button(
            noms[i + 1] + " →", key="suivant", on_click=ouvrir, args=(noms[i + 1],), width="stretch"
        )
    else:
        b.button(
            "Retour au marché", key="accueil", on_click=ouvrir, args=("Marché",), width="stretch"
        )
except (OSError, KeyError, ValueError, ImportError) as erreur:
    st.error(f"Vérifie les dépendances et les données du projet · {erreur}")

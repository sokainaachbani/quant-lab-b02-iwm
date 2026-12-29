"""Consultation RF + GARCH. Aucun appel au traitement quotidien ni au courtier."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import streamlit as st

from src import paper, strategy
from .commun import RACINE, VERT, BLEU, cartes, fr

DOSSIER = RACINE / "reports/paper_trading/forecasts"
CLE = "apercu_yahoo_b02"


def _archive(fichier):
    f = paper.read_json(fichier)
    paper.require(
        f["mode"] == "paper_only"
        and f["status"] == "FORECAST_ONLY"
        and f["Date"] == fichier.stem
        and f["Date"] < f["Target_Date"]
        and f["config_sha256"] == paper.digest(paper.CONFIG)
        and np.isfinite([f["Prevision"], f["Prevision_simple"], f["Sigma"]]).all()
        and f["Sigma"] > 0
        and np.isclose(np.expm1(f["Prevision"]), f["Prevision_simple"], rtol=0, atol=1e-12),
        "Archive incompatible avec le gel D08.",
    )
    return f


def calculer(now=None, charger=None):
    """Réestimation indicative sur les clôtures NYSE publiées, avec l'ancre D08 antérieure."""
    from src import paper_data as data, paper_forecast as pf

    stamp = pd.Timestamp.now(tz="UTC") if now is None else now.tz_convert("UTC")
    sessions = data.closed_sessions(stamp)
    pf.check(not sessions.empty, "Aucune séance disponible.")
    jour = sessions.index[-1]
    cible, ouverture = pf.next_session(jour)
    gel, modele, params, ref = pf.load_inputs()
    pf.check(
        sessions.market_open.iloc[-1] > pd.Timestamp(gel["frozen_at_utc"]), "Clôture avant le gel."
    )
    # Pour la même date, ne jamais réinjecter sa propre prévision dans GARCH.
    precedents = sorted(p for p in DOSSIER.glob("????-??-??.json") if p.stem < str(jour.date()))
    precedent = _archive(precedents[-1]) if precedents else ref.iloc[-1]
    ancre = pd.Timestamp(precedent["Date"]) if precedents else ref.index[-1]
    charger = data.download if charger is None else charger
    # Réutilisation de make_panel, sans toucher aux snapshots ni aux exports officiels.
    with TemporaryDirectory(prefix="iwm_") as dossier:
        for instrument in ("IWM", "SPY"):
            cours = charger(instrument, sessions)
            pf.check(cours.index.equals(sessions.index), f"Calendrier incomplet pour {instrument}.")
            cours[["Close"]].to_csv(Path(dossier) / f"{instrument}.csv", index_label="Date")
        panel = pf.make_panel(Path(dossier), jour)
    chemin = panel.loc[panel.index > ancre]
    pf.check(
        ancre in panel.index
        and not chemin.empty
        and chemin.index[0] == pd.Timestamp(precedent["Target_Date"]),
        "Raccordement GARCH impossible.",
    )
    resultat = pf.forecast_path(chemin, modele, params, precedent).iloc[-1]
    return {
        "Date": str(jour.date()),
        "Target_Date": str(cible.date()),
        "computed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "next_open_utc": ouverture.isoformat(),
        "Prevision": float(resultat.Prevision),
        "Prevision_simple": float(np.expm1(resultat.Prevision)),
        "Sigma": float(resultat.Sigma),
        "features": panel.iloc[-1].to_dict(),
    }


def recalculer(f):
    """Rejouer uniquement les données disponibles à l'horodatage de l'archive."""
    dossier = (RACINE / "data/paper_trading" / f["snapshot"]).resolve()
    paper.require(dossier.parent == paper.SNAPSHOTS.resolve(), "Chemin de collecte invalide.")

    def charge(ticker, sessions):
        fichier = dossier / f"{ticker}.csv"
        paper.require(
            paper.digest(fichier) == f["snapshot_sha256"][ticker],
            f"Les cours de {ticker} ont été modifiés.",
        )
        return pd.read_csv(fichier, parse_dates=["Date"]).set_index("Date")

    resultat = calculer(pd.Timestamp(f["acquired_utc"]), charge)
    paper.require(
        all(f[k] == resultat[k] for k in ("Date", "Target_Date"))
        and all(
            abs(f[k] - resultat[k]) <= 1e-12 for k in ("Prevision", "Prevision_simple", "Sigma")
        ),
        "La prévision recalculée diffère de l’archive. Vérifie les versions installées.",
    )
    return resultat


def chiffres(prevision, sigma, signal, cible):
    cartes(
        ("Rendement simple RF", fr(100 * prevision, 4) + " %", "Clôture à clôture", VERT),
        ("Volatilité GARCH", fr(100 * sigma, 4) + " %", "Écart-type journalier", BLEU),
        ("Signal", signal, "Décision après clôture"),
        ("Poids cible", fr(100 * cible) + " %", "Avant arrondi en parts"),
    )


def afficher():
    st.subheader("IWM · Prévision pour la séance suivante")
    st.caption(
        "Yahoo Finance · Clôtures ajustées IWM et SPY · Délai de 30 min après clôture NYSE. Aucun flux intrajournalier."
    )
    archives = sorted(DOSSIER.glob("????-??-??.json"))
    a, b = st.columns(2)
    hors_ligne = a.button(
        "Recalculer hors ligne", icon=":material/functions:", disabled=not archives, width="stretch"
    )
    en_ligne = b.button(
        "Actualiser depuis Yahoo Finance",
        icon=":material/refresh:",
        key="maj_apercu",
        width="stretch",
    )
    if hors_ligne:
        st.session_state.pop(CLE, None)
        try:
            with st.spinner("Recalcul avec les cours archivés…"):
                recalculer(_archive(archives[-1]))
            st.success(
                "Recalcul conforme à l’archive · 30 variables · Écart absolu maximal toléré de 10⁻¹² sur le rendement et la volatilité."
            )
        except (ValueError, ImportError, OSError, KeyError, RuntimeError) as erreur:
            st.warning(
                f"Recalcul indisponible. Affichage de l’archive sans validation du recalcul. {erreur}"
            )
    if en_ligne:
        st.session_state.pop(CLE, None)
        try:
            with st.spinner("Vérification des séances et calcul RF + GARCH…"):
                st.session_state[CLE] = calculer()
        except Exception as erreur:
            # Ne jamais laisser une ancienne collecte étiquetée comme une actualisation réussie.
            st.warning("Actualisation impossible. Seule l’archive locale est utilisable.")
            if isinstance(erreur, (ValueError, ImportError)):
                st.caption(str(erreur))
    f = st.session_state.get(CLE)
    if f is None:
        if not archives:
            st.info("Aucune prévision archivée. La démo historique reste disponible.")
            return
        f = _archive(archives[-1])
        source = "Archive locale D08 · Hors ligne"
    else:
        source = "Calcul indicatif · Yahoo Finance"
        if st.button("Revenir à l’archive locale"):
            st.session_state.pop(CLE, None)
            st.rerun()
    avant = pd.Timestamp(f["Date"]).strftime("%d/%m/%Y")
    apres = pd.Timestamp(f["Target_Date"]).strftime("%d/%m/%Y")
    st.markdown(f"**{source}** · Clôture du **{avant}** → séance du **{apres}**")
    ouverture = pd.Timestamp(f["next_open_utc"])
    st.caption(
        f"Calcul du {pd.Timestamp(f['computed_at_utc']):%d/%m/%Y à %H:%M UTC} · Ouverture cible le {ouverture:%d/%m/%Y à %H:%M UTC}."
    )
    if pd.Timestamp.now(tz="UTC") >= ouverture:
        st.info(
            "L’ouverture cible est passée. Cette prévision sert uniquement à l’analyse rétrospective."
        )
    st.markdown("**Cas pédagogique · Portefeuille initialement en liquidités**")
    mu, sigma = f["Prevision_simple"], f["Sigma"]
    signal = strategy.generate_signal(mu, sigma, 0.0)
    chiffres(mu, sigma, signal["Signal"], signal["Target_Weight"])
    signe = "dépasse" if mu > strategy.ENTRY_THRESHOLD else "ne dépasse pas"
    st.info(
        f"Le rendement prévu de {fr(100*mu,4)} % {signe} le seuil d’entrée de {fr(100*strategy.ENTRY_THRESHOLD)} %. "
        f"Le plafond lié au risque est de {fr(100*signal['Risk_Weight'])} %. Le poids cible dépend aussi du signal."
    )
    st.caption(
        "Simulation indépendante. « Suivi officiel D08 » indique la position enregistrée du portefeuille fictif. Aucune écriture au journal ni exécution d’ordre."
    )
    with st.expander("Voir les 30 variables et le calcul"):
        st.markdown(
            f"Random Forest prévoit un rendement logarithmique de **{fr(f['Prevision']*100,6)} %**. La règle utilise le rendement simple exp(prévision) − 1. GARCH actualise la variance avec la dernière erreur observée."
        )
        st.dataframe(
            pd.DataFrame(list(f["features"].items()), columns=["Variable", "Valeur décimale"]),
            hide_index=True,
            width="stretch",
        )

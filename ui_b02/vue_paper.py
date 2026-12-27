"""Simulation locale uniquement. Le rejeu et le suivi post-gel sont séparés."""

from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sqlite3
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import paper
from src.risk import construire_rf, reglage, PARAMS
from .commun import RACINE, lire, titre, cartes, VERT, BLEU, ROUGE, tracer, fr, exporter
from .moteur import base_d06, TRAIN_ML, params_rf, simuler_validation
from .poste import jour, usd, pourcent

SS = st.session_state
DB = RACINE / "reports" / "paper" / "portefeuille.sqlite"
DEMO = "Démo hors ligne"
SUIVI = "Nouvelles séances"
DOSSIER = "Journal enregistré"


def portefeuille(j):
    fini = j[j.Etat == "Clôturé"]
    derniere = j.iloc[-1]
    if fini.empty:
        capital, cash, parts, expo = 100000.0, 100000.0, 0, 0.0
    else:
        r = fini.iloc[-1]
        capital, cash, parts, expo = r.Equity, r.Cash, int(r.Shares), r.Exposure_Close
    cartes(
        (
            "Capital virtuel",
            usd(capital),
            usd(capital - 100000) + " depuis le départ",
            VERT if capital >= 100000 else ROUGE,
        ),
        ("Liquidités", usd(cash), "Après frais et glissement"),
        ("Position IWM", str(parts) + " parts", pourcent(expo) + " du capital"),
        ("Dernier signal", derniere.Signal, jour(derniere.Date), BLEU),
    )
    if derniere.Etat == "En attente":
        st.info(
            f"Décision du {jour(derniere.Date)} · {derniere.Signal} · {derniere.Reason}. Cible de {pourcent(derniere.Target_Weight)}. Quantité estimée à la clôture · {derniere.Estimation_delta:+.0f} parts. Ouverture attendue le {jour(derniere.Target_Date)}."
        )
    if not fini.empty:
        r = fini.iloc[-1]
        st.markdown(
            f"**Dernière clôture · {jour(r.Target_Date)}**   ·   Variation de {r.Quantity:+.0f} parts à l’ouverture   ·   Coûts {usd(r.Total_Cost)}   ·   Résultat net {usd(r.Net_PnL)}"
        )
        if len(fini) >= 2:
            fig = go.Figure(
                go.Scatter(
                    x=[fini.Date.iloc[0], *fini.Target_Date],
                    y=[100000, *fini.Equity],
                    mode="lines+markers" if len(fini) < 40 else "lines",
                    line_color=VERT,
                    name="Capital net",
                    hovertemplate="%{y:,.2f} USD<extra></extra>",
                )
            )
            op = fini[fini.Quantity != 0]
            fig.add_scatter(
                x=op.Target_Date,
                y=op.Equity,
                name="Transactions",
                mode="markers",
                marker=dict(color=BLEU, size=8),
                customdata=op.Quantity,
                hovertemplate="Variation · %{customdata} parts<extra></extra>",
            )
            fig.update_yaxes(ticksuffix=" $")
            if len(fini) < 30:
                fig.update_xaxes(
                    tickmode="array",
                    tickvals=fini.Target_Date.to_list()[::4],
                    ticktext=fini.Target_Date.dt.strftime("%d/%m").to_list()[::4],
                )
            tracer(fig, 235)
    st.subheader("Journal des décisions")
    q = (
        j.reindex(
            columns=[
                "Date",
                "Target_Date",
                "Etat",
                "Signal",
                "Target_Weight",
                "Quantity",
                "Shares",
                "Cash",
                "Equity",
                "Total_Cost",
                "Reason",
            ]
        )
        .iloc[::-1]
        .copy()
    )
    q.columns = [
        "Décision",
        "Cible",
        "État",
        "Signal",
        "Poids visé",
        "Variation",
        "Parts",
        "Cash $",
        "Capital $",
        "Coûts $",
        "Motif",
    ]
    for c in ("Décision", "Cible"):
        q[c] = q[c].map(jour)
    q["Poids visé"] = q["Poids visé"].map(pourcent)
    st.dataframe(q.round(2), hide_index=True, width="stretch", height=min(len(q) * 36 + 43, 330))


def avancer(k):
    SS["rejeu_b02"] = min(501, max(1, k))


def demo():
    j = simuler_validation()
    SS.setdefault("rejeu_b02", 5)
    n = SS["rejeu_b02"]
    a, b, c, e = st.columns([1, 1, 1, 1])
    for col, txt, k in [
        (a, "Recommencer", 1),
        (b, "Séance suivante", n + 1),
        (c, "Avancer de 5", n + 5),
        (e, "Fin de validation", 501),
    ]:
        col.button(
            txt,
            width="stretch",
            disabled=k == n or (n == 501 and k > n),
            on_click=avancer,
            args=(k,),
        )
    st.slider("Séances rejouées", 1, 501, key="rejeu_b02")
    q = j.iloc[:n].copy().assign(Etat="Clôturé", Version="DEMO-D06", Source="Validation 2023-2024")
    st.caption(
        "Rejeu RF + GARCH · Les 501 séances historiques sont indépendantes du journal post-gel. Seules les lignes déjà rejouées sont exportées."
    )
    portefeuille(q)
    exporter(q, "B02_DEMO_rejeu.csv")


def paquet(obj):
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for champ in ("prix", "journal"):
            z.writestr(
                champ + ".csv", pd.DataFrame(obj[champ]).to_csv(index=False).encode("utf-8-sig")
            )
        z.writestr(
            "metadonnees.json",
            json.dumps(
                {k: v for k, v in obj.items() if k not in ("prix", "journal")},
                indent=2,
                ensure_ascii=False,
            ),
        )
    return out.getvalue()


def historique(obj):
    if obj is None:
        st.info(
            "Aucune séance enregistrée. Utilise « Nouvelles séances » pour commencer le journal."
        )
        return
    j = pd.DataFrame(obj["journal"])
    for c in ["Date", "Target_Date"]:
        j[c] = pd.to_datetime(j[c])
    n = int((j.Etat == "Clôturé").sum())
    st.progress(
        min(n / 5, 1.0), text=f"{n} séances simulées et clôturées · Objectif D08 de cinq séances"
    )
    st.caption(
        f"{obj['version']} · Gel déclaré le {obj['gel']} · {obj['source']} · Dernier enregistrement UTC {obj['horodatage'][:19]}"
    )
    if j.Enregistre_UTC.nunique() < len(j):
        st.warning(
            "Import groupé détecté. Le compteur inclut les séances reconstituées. Les horodatages permettent de les distinguer des décisions enregistrées jour après jour."
        )
    portefeuille(j)
    a, b = st.columns(2)
    with a:
        exporter(j, "B02_paper_journal.csv")
    b.download_button(
        "Exporter le dossier de suivi",
        paquet(obj),
        file_name="B02_paper_suivi.zip",
        mime="application/zip",
        icon=":material/download:",
    )
    st.caption(
        "Le dossier contient les cours, les décisions et les horodatages. Un import groupé conserve sa date réelle d’enregistrement."
    )


def suivi(obj):
    st.caption(
        "B02-P1 · 100 000 USD virtuels · RF du D05 et paramètres GARCH enregistrés · Frais et glissement de 0,10 % par côté. Aucun compte de courtage."
    )
    st.write(
        "Importer les séances IWM et SPY ajustées depuis le 2 novembre 2026. Les 21 premières clôtures initialisent les variables. Les signaux commencent après la date de gel déclarée."
    )
    a, b = st.columns(2)
    origine = a.selectbox(
        "Source des cours",
        ["Yahoo Finance", "CSV local"] if not obj else [obj["source"]],
        disabled=obj is not None,
    )
    limite = paper.cloture_disponible().date()
    gel_modele = pd.Timestamp(
        json.loads(
            (RACINE / "models/optimized/frozen_models_manifest.json").read_text(encoding="utf-8")
        )["frozen_at_utc"]
    ).date()
    if limite < gel_modele:
        st.info("Aucune séance disponible depuis le gel du modèle de référence.")
        return
    gel = b.date_input(
        "Date réelle de gel des règles",
        value=pd.Timestamp(obj["gel"]).date() if obj else None,
        min_value=gel_modele,
        max_value=limite,
        disabled=obj is not None,
        format="DD/MM/YYYY",
    )
    if origine == "Yahoo Finance":
        if st.button("Charger les séances clôturées", icon=":material/refresh:"):
            SS.pop("paper_cours", None)
            try:
                with st.spinner("Lecture des cours ajustés…"):
                    SS["paper_cours"] = paper.telecharger()
            except Exception as exc:
                st.warning(
                    "Téléchargement indisponible. Le CSV local permet de continuer. "
                    + str(exc)[:220]
                )
        p = SS.get("paper_cours")
    else:
        st.download_button(
            "Modèle CSV",
            (",".join(paper.COLS) + "\n").encode(),
            "B02_format_paper.csv",
            mime="text/csv",
        )
        f = st.file_uploader(
            "CSV complet · Date AAAA-MM-JJ, ouverture et clôture IWM, clôture SPY", type="csv"
        )
        p = None
        if f is not None:
            if f.size > 2_000_000:
                raise ValueError("Ce fichier dépasse 2 Mo.")
            p = paper.controle(pd.read_csv(f, encoding="utf-8-sig"))
    if p is None:
        return
    st.caption(
        f"{len(p)} séances · {jour(p.Date.iloc[0])} au {jour(p.Date.iloc[-1])} · Fuseau de New York"
    )
    with st.expander("Vérifier les cours"):
        st.dataframe(p, width="stretch", hide_index=True)
        st.download_button(
            "Conserver ces cours",
            p.to_csv(index=False).encode("utf-8-sig"),
            "B02_cours_paper.csv",
            mime="text/csv",
        )
    if not gel:
        st.info("Indique la date de gel documentée pour prévisualiser la simulation.")
        return
    t = lire(TRAIN_ML)
    if "paper_rf" not in SS or not SS.paper_rf[0].equals(t):
        with st.spinner("Reconstitution de la forêt de référence sur Train…"):
            SS.paper_rf = (t, construire_rf(t, params_rf()))
    pre = paper.previsions(p, SS.paper_rf[1], reglage(lire(PARAMS)), t.IWM_Vol_20.median())
    j, att = paper.simuler(pre, gel)
    table = paper.ecritures(j, att, paper.VERSION, origine, gel)
    st.subheader("Aperçu avant enregistrement")
    portefeuille(table)
    st.caption(
        "Le premier enregistrement fixe la source et la date de gel. Le dernier signal attend les cours de la prochaine séance. Les lignes précédentes sont recalculées pour vérifier que le suivi reste cohérent. Une révision de l’historique bloque l’ajout."
    )
    verif = st.checkbox("Je confirme la provenance réelle des cours ajustés et la date de gel.")
    if st.button("Enregistrer dans le journal local", type="primary", disabled=not verif):
        paper.enregistrer(DB, p, gel, origine, table)
        st.success("Journal enregistré. Les exports sont disponibles sous « Journal enregistré ».")


def afficher():
    titre(
        "06",
        "Paper trading",
        "IWM · Portefeuille virtuel · Aucun ordre réel",
        badge="Simulation locale",
    )
    with st.container(border=True, key="graphique"):
        mode = (
            st.segmented_control(
                "Mode",
                [DEMO, SUIVI, DOSSIER],
                default=DEMO,
                key="mode_paper",
                label_visibility="collapsed",
            )
            or DEMO
        )
        if mode == DEMO:
            demo()
        else:
            try:
                obj = paper.charger(DB)
                if mode == SUIVI:
                    suivi(obj)
                else:
                    historique(obj)
            except (ValueError, KeyError, OSError, sqlite3.Error) as e:
                st.error(f"Suivi local · {e}")

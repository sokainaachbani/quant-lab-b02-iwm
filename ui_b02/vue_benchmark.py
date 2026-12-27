"""Diagnostic des erreurs et du sens des prévisions, pour les références et les essais."""

from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .benchmark import (
    CLASSES,
    DIRECTION,
    EQUILIBRE,
    HAUSSES,
    BAISSES,
    TRIS,
    tableau,
    confusion,
    classer,
    filtrer,
    journal,
)
from .comparaison import RF, NOMS
from .commun import VERT, BLEU, fr, cartes, tracer, exporter

VUES = ("Prévisions", "Résidus", "Directions", "Classement", "Journal")
SS = st.session_state


def matrice(nom, m):
    zeros = m[2, :].sum() > 0 or m[:, 2].sum() > 0
    labels = CLASSES if zeros else CLASSES[:2]
    texte = f'<section class="b02-mat"><h4>{escape(nom)}</h4><table><thead><tr><th>Observé ↓<br>Prévu →</th>'
    for label in labels:
        texte += f"<th>{label}</th>"
    texte += "<th>Total réel</th></tr></thead><tbody>"
    for i, label in enumerate(labels):
        n = m[i].sum()
        texte += f"<tr><th>{label}</th>"
        for j in range(len(labels)):
            v = m[i, j]
            c = "ok" if i == j else "err" if v else ""
            part = fr(100 * v / n) + " %" if n else "—"
            texte += f'<td class="{c}">{int(v)}<small>{part}</small></td>'
        texte += f"<th>{n}</th></tr>"
    texte += (
        "<tr><th>Total prévu</th>"
        + "".join(f"<th>{m[:,j].sum()}</th>" for j in range(len(labels)))
        + f"<th>{m.sum()}</th></tr>"
    )
    return (
        texte
        + f"</tbody></table><footer>{m.trace()} directions correctes sur {m.sum()} · {fr(100*m.trace()/m.sum())} %</footer></section>"
    )


def directions(base, pred, t, noms):
    st.markdown(
        "**Matrices de confusion** · Les pourcentages se lisent par ligne, pour chaque sens observé."
    )
    st.html(
        '<div class="b02-duo">'
        + "".join(matrice(n, confusion(base.Realise, pred[n])) for n in noms)
        + "</div>"
    )
    stats = t.loc[noms, [HAUSSES, BAISSES, EQUILIBRE]]
    st.dataframe(
        stats.reset_index(),
        hide_index=True,
        width="stretch",
        column_config={k: st.column_config.NumberColumn(format="%.2f") for k in stats},
    )
    st.caption(
        "Le score équilibré est la moyenne des taux de détection des hausses et des baisses. Une prévision nulle manque une hausse ou une baisse. Si un sens est absent des observations, son taux et le score équilibré sont indéfinis."
    )
    lignes = []
    for n in noms:
        m = confusion(base.Realise, pred[n])
        for i, u in enumerate(CLASSES):
            for j, v in enumerate(CLASSES):
                lignes.append(
                    [
                        n,
                        u,
                        v,
                        m[i, j],
                        100 * m[i, j] / m[i].sum() if m[i].sum() else np.nan,
                        t.loc[n, EQUILIBRE],
                    ]
                )
    exporter(
        pd.DataFrame(
            lignes,
            columns=[
                "Modele",
                "Observe",
                "Prevu",
                "Nombre",
                "Pourcentage_ligne",
                "Score_equilibre_pct",
            ],
        ),
        "B02_matrices_directions.csv",
    )


def classement(t):
    a, b, c = st.columns(3)
    tri = a.selectbox("Trier par", TRIS, key="tri_b02")
    modes = (
        ["Références", "Mes essais", "Tout"] if (t.Origine != "Référence").any() else ["Références"]
    )
    portee = b.selectbox("Séries incluses", modes, key="portee_b02")
    categories = classer(t, tri, portee)
    groupe = c.selectbox(
        "Famille", ["Toutes"] + sorted(categories.Famille.unique()), key="filtre_famille_b02"
    )
    tab = classer(t, tri, portee, groupe)
    if tab.empty:
        st.info("Aucun résultat pour cette sélection.")
        return
    bas = tri in ("MAE", "RMSE")
    if tab[tri].notna().any():
        premiers = tab.index[tab.Rang == 1].tolist()
        meilleur = fr(tab.iloc[0][tri], 6 if bas else 2) + ("" if bas else " %")
        st.markdown(
            f"**En tête · {' et '.join(premiers)}** &nbsp; · &nbsp; {tri} &nbsp; **{meilleur}**"
        )
    st.caption(
        f"{len(tab)} séries · {'Une erreur plus faible est préférable.' if bas else 'Un taux plus élevé est préférable.'} Le rang utilise les valeurs complètes. Les égalités exactes partagent le même rang."
    )
    if portee == "Tout":
        st.caption(
            "Les essais ou rejeux peuvent reproduire les références. Les deux lignes restent visibles pour faciliter le contrôle."
        )
    ordre = [
        "Rang",
        "Modèle",
        "MAE",
        "RMSE",
        DIRECTION,
        EQUILIBRE,
        HAUSSES,
        BAISSES,
        "Sens correct",
        "Origine",
        "Famille",
    ]
    d = tab.reset_index()
    nombres = {
        k: st.column_config.NumberColumn(format="%.6f" if k in ("MAE", "RMSE") else "%.2f")
        for k in TRIS
    }
    st.dataframe(
        d[ordre],
        hide_index=True,
        width="stretch",
        height=min(720, 39 + 35 * len(d)),
        column_config=nombres,
    )
    st.caption(
        "MAE et RMSE en rendement décimal. Le CSV contient aussi les effectifs, les prévisions nulles et les erreurs par modèle."
    )
    exporter(d, "comparaison_B02_validation.csv")


def seances(df):
    a, b, c = st.columns([1, 1.6, 1.5])
    an = a.selectbox(
        "Année cible",
        ["Toutes"] + sorted(df.Target_Date.dt.year.astype(str).unique()),
        key="annee_b02",
    )
    choix = ["Toutes", "Erreurs de sens", "Hausses manquées", "Baisses manquées"]
    if "Desaccord" in df:
        choix.append("Désaccords")
    flt = b.selectbox("Séances", choix, key="filtre_journal_b02")
    tri = c.selectbox(
        "Ordre",
        ["Plus récentes", "Plus anciennes", "Erreurs les plus fortes"],
        key="ordre_journal_b02",
    )
    d = filtrer(df, flt, an).sort_values(
        "Erreur_absolue" if tri == "Erreurs les plus fortes" else "Target_Date",
        ascending=tri == "Plus anciennes",
        kind="stable",
    )
    st.caption(
        f"{len(d)} séances sur {len(df)} · Décision à la clôture puis réalisation à la séance suivante. Le filtre porte sur le journal et son export."
    )
    if d.empty:
        st.info("Aucune séance ne correspond à ces critères.")
        return
    lignes = (
        d[["Date", "Target_Date", "Realise", "Prevision", "Residu", "Erreur_absolue", "Correct"]]
        .rename(
            columns={
                "Date": "Décision",
                "Target_Date": "Cible",
                "Realise": "Observé",
                "Prevision": "Prévu",
                "Residu": "Résidu",
                "Erreur_absolue": "Erreur absolue",
                "Correct": "Sens correct",
            }
        )
        .copy()
    )
    if "Comparateur" in d:
        lignes["Comparateur"] = d.Prevision_comparateur
        lignes["Accord"] = ~d.Desaccord
    for nom in ("Décision", "Cible"):
        lignes[nom] = lignes[nom].dt.strftime("%d/%m/%Y")
    for nom in ("Observé", "Prévu", "Résidu", "Erreur absolue", "Comparateur"):
        if nom in lignes:
            lignes[nom] = lignes[nom].map(lambda v: fr(v * 100, 4) + " %")
    st.dataframe(lignes, hide_index=True, width="stretch", height=min(465, 40 + 35 * len(d)))
    st.caption("Le CSV conserve les rendements décimaux et la précision complète des deux séries.")
    exporter(d, "B02_journal.csv")


def courbes(df, noms, mode):
    fig = go.Figure()
    traces = [(noms[0], df.Prevision, VERT)]
    if len(noms) > 1:
        traces.append((noms[1], df.Prevision_comparateur, BLEU))
    if mode == "Prévisions":
        if st.checkbox("Afficher les rendements observés", value=True, key="afficher_reel_b02"):
            traces.insert(0, ("Observé", df.Realise, "#99afc6"))
    else:
        traces = [(nom, df.Realise - y, c) for nom, y, c in traces]
        st.caption(
            "Résidu = rendement observé − prévision. Un résidu positif indique une sous-estimation du rendement."
        )
    for nom, y, c in traces:
        fig.add_trace(
            go.Scatter(
                x=df.Target_Date,
                y=y * 100,
                name=nom,
                mode="lines",
                line=dict(color=c, width=1.6),
                hoverlabel=dict(namelength=-1),
                hovertemplate=nom + " · %{y:.4f} %<extra></extra>",
            )
        )
    if len(noms) > 1 and np.allclose(df.Prevision, df.Prevision_comparateur, rtol=0, atol=1e-7):
        st.caption("Les deux séries se superposent à la précision du graphique.")
    fig.update_yaxes(ticksuffix=" %")
    tracer(fig, 330)
    if mode == "Résidus":
        i = df.Erreur_absolue.idxmax()
        st.markdown(
            f"**Plus grand écart absolu du modèle étudié** · {df.Target_Date[i]:%d/%m/%Y} · {fr(df.Erreur_absolue[i]*100,4)} points de pourcentage"
        )

        def details(n, s):
            return {
                "Modèle": n,
                "Résidu moyen": s.mean(),
                "Médiane": s.median(),
                "Écart-type": s.std(ddof=0),
                "Sous-estimations": int((s > 0).sum()),
                "Surestimations": int((s < 0).sum()),
            }

        st.dataframe(
            pd.DataFrame([details(n, s) for n, s, _ in traces]),
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="%.7f")
                for k in ("Résidu moyen", "Médiane", "Écart-type")
            },
        )
        st.caption("Les statistiques du tableau et les rendements du CSV sont en décimal.")
    exporter(df, "previsions_et_residus_B02.csv")


def benchmark(base, pred, sources, infos, mem):
    t = tableau(base, pred, mem)
    dernier, ref = SS.get("choix_b02", (RF, NOMS["Historical_Mean"]))
    if SS.get("modele_b02") not in pred:
        SS["modele_b02"] = dernier if dernier in pred else RF
    a, b = st.columns(2)
    nom = a.selectbox("Modèle étudié", list(pred), key="modele_b02")
    options = [k for k in pred if k != nom]
    if options:
        if SS.get("reference_b02") not in options:
            SS["reference_b02"] = next(
                n for n in [ref, RF, NOMS["Historical_Mean"], options[0]] if n in options
            )
        ref = b.selectbox("Comparer avec", options, key="reference_b02")
    else:
        ref = None
    SS["choix_b02"] = (nom, ref)
    r = t.loc[nom]

    def ecart(k):
        if not ref:
            return "Validation 2023–2024"
        x = r[k] - t.loc[ref, k]
        precision = 7 if k in ("MAE", "RMSE") else 2
        texte = fr(abs(x), precision)
        if round(abs(x), precision) == 0:
            return "Écart nul à l’arrondi"
        return (
            ("+ " if x > 0 else "− ")
            + texte
            + (" pt" if k not in ("MAE", "RMSE") else "")
            + " vs comparateur"
        )

    cartes(
        ("MAE", fr(r.MAE, 6), ecart("MAE")),
        ("RMSE", fr(r.RMSE, 6), ecart("RMSE")),
        (
            "Direction correcte",
            fr(r[DIRECTION]) + " %",
            f"{int(r['Sens correct'])} / {len(base)} · {ecart(DIRECTION)}",
            VERT,
        ),
        ("Score équilibré", fr(r[EQUILIBRE]) + " %", ecart(EQUILIBRE), BLEU),
    )
    with st.container(border=True, key="benchmark_b02"):
        mode = st.radio(
            "Analyse", VUES, horizontal=True, key="analyse_b02", label_visibility="collapsed"
        )
        noms = [nom] + ([ref] if ref else [])
        if mode == "Classement":
            st.caption(
                "Les indicateurs du haut décrivent le modèle étudié. Les filtres ci-dessous s’appliquent au classement et à son export."
            )
            classement(t)
        elif mode == "Directions":
            directions(base, pred, t, noms)
        else:
            d = journal(base, pred, nom, ref)
            if mode == "Journal":
                seances(d)
            else:
                courbes(d, noms, mode)
    with st.expander(f"Sources et contrôles · {len(t)} séries"):
        st.write(
            "Les 502 clôtures donnent 501 paires de dates communes. Les prévisions sont alignées sur la séance cible. Le signe exact détermine la direction, zéro compris. Une erreur plus faible et un taux de détection plus élevé sont préférables."
        )
        for msg in infos:
            st.warning(msg)
        st.dataframe(
            pd.DataFrame(list(sources.items()), columns=["Série", "Origine"]),
            hide_index=True,
            width="stretch",
        )

        if st.button("Recalculer les cinq baselines", icon=":material/calculate:"):
            from .commun import lire
            from .comparaison import references, aligner

            train = lire("data/processed/ml_splits/train_features.csv")
            val = lire("data/processed/ml_splits/validation_features.csv")
            aligner(base, val, {"IWM_Return_Current": "r"})
            calcul = references(train, val)
            t = base.assign(**calcul)
            st.caption(
                "La moyenne historique utilise les cibles de Train. Les moyennes mobiles utilisent les rendements connus à la clôture."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Baseline": n,
                            "MAE": np.abs(base.Realise - y).mean(),
                            "Écart maximal avec la référence": (
                                np.max(np.abs(y - pred[n])) if n in pred else np.nan
                            ),
                        }
                        for n, y in calcul.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Exporter les cinq baselines",
                t.to_csv(index=False).encode("utf-8-sig"),
                "B02_baselines.csv",
                mime="text/csv",
                on_click="ignore",
            )

"""Interactions et visualisation de la famille des arbres du laboratoire D07."""

from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .arbres import CODES, configuration, entrainer_arbre, inspecter
from .coefficients import variable_lineaire
from .commun import RACINE, VERT, BLEU, fr, lire
from .comparaison import ML, NOMS
from .lineaires import MANIFESTE

STYLE = """
<style>
.b02-tree {overflow:auto; border:1px solid #e0e8f0; border-radius:14px; background:#f8fafc; padding:18px 8px; max-height:610px; color:#16304c; font-size:13px}
.b02-tree .branch {display:flex;flex-direction:column;align-items:center;position:relative;min-width:max-content}
.b02-tree .fork {display:flex;position:relative;justify-content:center;padding-top:16px}
.b02-tree .fork:before {content:"";position:absolute;top:0;left:50%;height:16px;border-left:2px solid #b1c4d4}
.b02-tree .fork>.branch {padding-top:30px}
.b02-tree .fork>.branch:before {content:"";position:absolute;top:0;width:var(--edge);height:30px;border-top:2px solid #b1c4d4}
.b02-tree .fork>.branch:first-child:before {left:50%;border-left:2px solid #b1c4d4;border-top-left-radius:9px}
.b02-tree .fork>.branch:last-child:before {right:50%;border-right:2px solid #b1c4d4;border-top-right-radius:9px}
.b02-tree .taken>.fork:before,.b02-tree .fork>.branch.taken:before {border-color:#008575}
.b02-tree .node {width:174px;box-sizing:border-box;margin:0 6px;padding:9px 5px;text-align:center;background:white;border:1px solid #cddae6;border-radius:10px;font-variant-numeric:tabular-nums;line-height:1.45}
.b02-tree .node strong {display:block;font-size:14px;font-weight:650}
.b02-tree .node small {display:block;color:#577085;font-size:12px}
.b02-tree .taken>.node {background:#e6fbf5;border-color:#058275;color:#056256}
.b02-tree .taken>.leaf {background:#06796c;color:white}
.b02-tree .taken>.leaf small {color:#e2fff7}
.b02-tree .choice {position:absolute;top:5px;background:#f8fafc;line-height:20px;padding:0 6px;font-weight:650;color:#5f7287;font-size:12px}
.b02-tree .taken>.choice {color:#057468}
.b02-tree .leaf {background:#eff3f9}
.b02-tree.compact .node {width:136px;margin:0 5px;font-size:12px;line-height:1.3;padding:5px 1px}
.b02-tree.compact .node strong {font-size:12px}
.b02-tree.compact .node small {font-size:11px}
.b02-tree.compact .fork {padding-top:8px}
.b02-tree.compact .fork:before {height:8px}
.b02-tree.compact .fork>.branch {padding-top:24px}
.b02-tree.compact .fork>.branch:before {height:24px}
.b02-tree.compact .choice {top:3px;line-height:18px}
</style>
"""


def taux(x, dec=4):
    return fr(x * 100, dec) + " %"


def schema(vue, noms):
    t = vue["arbre"].tree_

    # Chaque feuille occupe une colonne. Relier le centre de chaque sous-arbre
    # au centre du parent, même quand les deux côtés ont des largeurs différentes.
    largeurs = {}
    for i in reversed(range(t.node_count)):
        g, d = t.children_left[i], t.children_right[i]
        largeurs[i] = 1 if g == -1 else largeurs[g] + largeurs[d]

    def branche(i, choix="", voisin=0):
        classe = "branch taken" if i in vue["chemin"] else "branch"
        longueur = 50 * largeurs[voisin] / largeurs[i]
        texte = f'<div class="{classe}" style="--edge:{longueur:.5f}%">'
        if choix:
            texte += f'<span class="choice">{choix}</span>'
        n = int(t.weighted_n_node_samples[i])
        gauche, droite = int(t.children_left[i]), int(t.children_right[i])
        if gauche == -1:
            texte += f'<div class="node leaf">Prévision<strong>{taux(t.value[i,0,0])}</strong><small>{n} observations</small></div>'
        else:
            nom = escape(noms[t.feature[i]])
            texte += f'<div class="node"><strong>{nom}</strong>≤ {taux(t.threshold[i])} ?<small>{n} observations</small></div>'
            texte += (
                '<div class="fork">'
                + branche(gauche, "Oui", droite)
                + branche(droite, "Non", gauche)
                + "</div>"
            )
        return texte + "</div>"

    compact = " compact" if largeurs[0] > 4 or vue["arbre"].get_depth() > 3 else ""
    return (
        STYLE
        + f'<div class="b02-tree{compact}" role="group" aria-label="Arbre de régression">'
        + branche(0)
        + "</div>"
    )


def regler(p):
    lignes = [
        (
            "max_depth",
            p["max_depth"],
            "Nombre maximal de décisions successives jusqu’à une feuille.",
        ),
        (
            "min_samples_split",
            p["min_samples_split"],
            "Nombre minimal d’observations dans un nœud pour envisager une séparation.",
        ),
        (
            "min_samples_leaf",
            p["min_samples_leaf"],
            "Nombre minimal d’observations dans chaque feuille.",
        ),
        (
            "max_features",
            taux(p["max_features"], 2),
            f"À chaque séparation, l’arbre examine en principe {max(1,int(30*p['max_features']))} variables parmi 30.",
        ),
        (
            "random_state",
            p["random_state"],
            "Graine qui permet de reproduire les tirages aléatoires.",
        ),
    ]
    if "n_estimators" in p:
        lignes.insert(
            0,
            ("n_estimators", p["n_estimators"], "Nombre d’arbres dont on moyenne les prévisions."),
        )
    st.dataframe(
        [{"Paramètre": k, "Valeur": str(v), "Interprétation": exp} for k, v, exp in lignes],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Les valeurs complètes du manifeste D05 sont utilisées pour l’entraînement. Optuna a déjà effectué la sélection sur Train."
    )


def parcours(e):
    code = e["code"]
    foret = code == "random_forest"
    base = e["base"]
    a, b = st.columns([2, 1])
    choix = [f"{d:%d/%m/%Y}  →  {t:%d/%m/%Y}" for d, t in zip(base.Date, base.Target_Date)]
    date = a.selectbox("Décision à la clôture → séance prévue", choix, key="date_arbre_" + code)
    ligne = choix.index(date)
    numero = 1
    if foret:
        numero = b.number_input(
            "Arbre de la forêt",
            min_value=1,
            max_value=len(e["modele"].estimators_),
            value=1,
            step=1,
            key="numero_b02",
        )
    vue = inspecter(e, ligne, numero)
    if foret:
        st.markdown(
            f"**Arbre {numero}** · {taux(vue['prediction'])}　 **Moyenne des {len(e['modele'].estimators_)} arbres** · {taux(e['previsions'][ligne])}"
        )
    else:
        st.markdown(
            f"**Prévision de l’arbre** · {taux(vue['prediction'])}　 **Rendement observé** · {taux(base.Realise.iloc[ligne])}"
        )
    st.caption(
        "Suis les cases vertes depuis le haut. Une feuille donne la moyenne des rendements cibles de Train qui y arrivent. Les seuils affichés sont arrondis."
    )
    st.html(schema(vue, e["variables"]))
    if foret:
        st.caption(
            "Le schéma représente un seul arbre. Les effectifs comptent les tirages répétés de Train. Fais défiler le schéma si nécessaire."
        )
    else:
        visites = int((vue["arbre"].apply(e["x_val"]) == vue["chemin"][-1]).sum())
        st.caption(
            f"Sur les {len(base)} séances de validation, {visites} aboutissent à cette feuille. Les effectifs du schéma correspondent à Train."
        )
    for i, (nom, val, seuil, oui) in enumerate(vue["etapes"], 1):
        st.markdown(
            f"**{i}.** `{nom}` · {variable_lineaire(nom)}  \n{taux(val,6)} {'≤' if oui else '>'} {taux(seuil,6)} → branche **{'Oui' if oui else 'Non'}**"
        )
    if not vue["etapes"]:
        st.caption("Cet arbre contient une seule feuille.")


def importance(e, explication=None):
    table = e["importance"].copy()
    table["Description"] = table.Variable.map(variable_lineaire)
    cle = e["code"]
    actifs = int((table.Importance > 0).sum())
    toutes = st.checkbox("Afficher les 30 variables", key="toutes_" + cle)
    vue = table if toutes else table[table.Importance > 0].head(10)
    st.markdown(
        f"**{actifs} variables sur 30** ont une importance positive. "
        + ("Classement complet." if toutes else f"Les {len(vue)} premières sont affichées.")
    )
    if len(vue):
        fig = go.Figure(
            go.Bar(
                x=vue.Importance.to_list(),
                y=vue.Variable.to_list(),
                orientation="h",
                marker_color=[VERT if v.startswith("IWM_") else BLEU for v in vue.Variable],
                customdata=vue.Description.to_list(),
                text=[taux(v, 2) for v in vue.Importance],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>%{customdata}<br>Importance · %{x:.3%}<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_white",
            height=max(154, 29 * len(vue) + 65),
            margin=dict(l=8, r=65, t=5, b=24),
            separators=", ",
            bargap=0.35,
            font=dict(family="Arial", size=12, color="#304760"),
        )
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_xaxes(
            tickformat=".0%", range=[0, max(0.01, 1.04 * vue.Importance.max())], gridcolor="#e7edf2"
        )
        st.plotly_chart(
            fig, width="stretch", theme=None, config={"displaylogo": False}, key="poids_" + cle
        )
    st.caption(
        explication
        or "Vert · IWM　 Violet · SPY. L’importance mesure la part de réduction de l’erreur quadratique apportée par les séparations sur Train. Pour la forêt, elle est agrégée sur tous les arbres."
    )
    st.caption(
        "Ce pourcentage ne donne ni le sens d’une variation ni une probabilité de hausse. Des variables corrélées peuvent se partager cette importance."
    )
    st.download_button(
        "Exporter les 30 importances",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"B02_{cle}_importance.csv",
        mime="text/csv",
        on_click="ignore",
        icon=":material/download:",
    )


def experience_arbres(base, pred, sources, selectionner, train, val, *, modele):
    with st.container():
        a, b, c = st.columns([1.1, 1.35, 1], vertical_alignment="bottom")
        code = next(c for c in CODES if ML[c] == modele)
        a.markdown("Variables")
        a.markdown("**30 · IWM et SPY**")
        famille = ML[code]
        stock = st.session_state.setdefault("essais_arbres", {})
        for k, e in list(stock.items()):
            if not e["base"].equals(base):
                del stock[k]
        try:
            contenu = (RACINE / MANIFESTE).read_text(encoding="utf-8-sig")
            p = configuration(contenu, code)
        except (OSError, ValueError) as exc:
            st.warning(f"Vérifie {MANIFESTE}. {exc}")
            return
        nb = p.get("n_estimators", 1)
        b.markdown("Réglages D05")
        b.markdown(f"**{nb} {'arbre' if nb==1 else 'arbres'} · profondeur max. {p['max_depth']}**")
        lancer = c.button(
            f"Entraîner {famille}", width="stretch", icon=":material/play_arrow:", type="primary"
        )
        st.write(
            "L’arbre sépare les séances de Train selon des seuils et prévoit un rendement moyen pour chaque groupe."
            if nb == 1
            else "Chaque arbre apprend sur un tirage avec remise de Train. Random Forest fait la moyenne de leurs prévisions."
        )
        st.caption("L’essai utilise les réglages du D05 et laisse le backtest inchangé.")
        if st.checkbox("Expliquer les réglages du D05", key="reglages_" + code):
            regler(p)
        if lancer:
            try:
                with st.spinner("Entraînement sur Train…"):
                    e = entrainer_arbre(base, lire(train), lire(val), code, contenu)
                stock[code] = e
                selectionner(e["nom"], famille if famille in pred else NOMS["Historical_Mean"])
            except (ImportError, OSError, ValueError, KeyError, ArithmeticError) as exc:
                st.error(f"Essai non ajouté · {exc}")
        for k, e in stock.items():
            pred[e["nom"]] = e["previsions"]
            sources[e["nom"]] = f"Essai en mémoire · {train} · {val} · {MANIFESTE}"
        if code not in stock:
            return
        e = stock[code]
        st.success(
            f"{e['nom']} · {e['n']} observations Train · {fr(e['temps'],3)} s · {len(base)} prévisions"
        )
        if p != e["params"]:
            st.info("Les réglages du projet ont changé. Relance l’entraînement pour les appliquer.")
        if famille in pred:
            ecart = float(np.max(np.abs(e["previsions"] - pred[famille])))
            if ecart <= 1e-8:
                ecart_fr = f"{ecart:.3g}".replace(".", ",")
                st.caption(
                    f"Prévisions conformes à la série enregistrée sur les {len(base)} dates · Écart maximal {ecart_fr} en rendement décimal."
                )
            else:
                st.warning(
                    f"Écart maximal {ecart:.6g} avec le modèle enregistré. Vérifie les données, les réglages et la version de scikit-learn."
                )
        else:
            st.warning("Série D05 absente. Comparaison proposée avec la moyenne historique.")
        vue = st.radio(
            "Explorer l’essai",
            ["Parcours d’une séance", "Importance des variables"],
            horizontal=True,
            key="vue_" + code,
            label_visibility="collapsed",
        )
        if vue.startswith("Parcours"):
            parcours(e)
        else:
            importance(e)
        if st.button(f"Retirer l’essai {famille}", key="retirer_" + code):
            del stock[code]
            st.rerun()

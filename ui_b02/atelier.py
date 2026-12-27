"""Navigation des entraînements B02 et registre des essais de la session Streamlit."""

import streamlit as st
from .benchmark import FAMILLES, en_memoire, tableau, EQUILIBRE, DIRECTION, famille
from .commun import DOSSIER, fr, cartes, VERT, BLEU, exporter
from .comparaison import RF, NOMS
from .vue_benchmark import benchmark

SS = st.session_state
NAV = ("Entraînement", "Benchmark", "Mes essais")
MODELES = {m: g for g, noms in FAMILLES.items() for m in noms}


def choisir(nom, reference=None):
    SS["choix_b02"] = (nom, reference)
    SS["zone_b02"] = "Benchmark"
    SS["analyse_b02"] = "Prévisions"


def revenir(nom):
    modele = nom.split(" · ")[0]
    groupe = MODELES[modele]
    SS["zone_b02"] = "Entraînement"
    SS["groupe_b02"] = groupe
    SS["groupe_memo"] = groupe
    SS.setdefault("modeles_memo", {})[groupe] = modele
    SS["modele_atelier"] = modele
    gele = "gelé" in nom
    if modele in ("XGBoost", "MLP"):
        SS["mode_xgb" if modele == "XGBoost" else "mlp_mode"] = (
            "Rejouer le modèle gelé" if gele else "Réentraîner sur Train"
        )


def reglage(m):
    """Rétablir les réglages de l’essai après destruction des widgets inactifs."""
    if m == "Ridge":
        e = SS.get("essais_lineaires", {}).get(m)
        if e and "manuel_ridge" not in SS:
            manuel, alpha, _ = e["parametres"]
            SS["manuel_ridge"] = manuel
            if manuel:
                SS["alpha_b02"] = alpha
    if m in FAMILLES["Séries temporelles"]:
        e = SS.get("experiences_eco", {}).get(m)
        if e and "choix_ordre" in e and "ordre_" + m not in SS:
            SS["ordre_" + m] = e["choix_ordre"]
    if m in ("MLP", "XGBoost"):
        cle = "mlp_mode" if m == "MLP" else "mode_xgb"
        if cle not in SS and cle in SS.get("modes_b02", {}):
            SS[cle] = SS["modes_b02"][cle]


def essais(base, pred, mem):
    st.subheader("Essais conservés dans cette session")
    if not mem:
        st.info(
            "Aucun essai pour le moment. Entraîne un modèle ou rejoue un modèle gelé pour le retrouver ici."
        )
        st.button("Choisir un modèle", on_click=SS.update, args=({"zone_b02": "Entraînement"},))
        return
    st.caption(
        "Les calculs restent en mémoire quand tu changes de famille. Chaque modèle conserve son dernier calcul. Les rejeux sont séparés des entraînements. Fermer la session efface les essais."
    )
    t = tableau(base, {n: pred[n] for n in mem}, mem)
    t["Durée (s)"] = [mem[n]["temps"] for n in t.index]
    for nom, r in t.iterrows():
        with st.container(border=True, key="essai_ligne_" + str(t.index.get_loc(nom))):
            a, b, c = st.columns([2.6, 1, 1], vertical_alignment="center")
            a.markdown(f"**{nom}**")
            a.caption(
                f"{famille(nom)} · {fr(r['Durée (s)'],3)} s · MAE {fr(r.MAE,6)} · {int(r['Sens correct'])} / {len(base)} directions correctes"
            )
            b.button("Explorer", key="expl_" + nom, width="stretch", on_click=revenir, args=(nom,))
            c.button(
                "Comparer",
                key="comp_" + nom,
                width="stretch",
                on_click=choisir,
                args=(nom, nom.split(" · ")[0]),
            )
    exporter(t.reset_index(), "B02_essais.csv")


def apercu(base, pred, mem, modele):
    locaux = [nom for nom in mem if nom.split(" · ")[0] == modele]
    if modele in ("MLP", "XGBoost"):
        gele = SS.get("mlp_mode" if modele == "MLP" else "mode_xgb", "").startswith("Rejouer")
        locaux = [n for n in locaux if ("gelé" in n) == gele]
    nom = locaux[-1] if locaux else modele
    if nom not in pred:
        return
    r = tableau(base, {nom: pred[nom]}, mem).iloc[0]
    ref = modele if nom != modele else (NOMS["Historical_Mean"] if modele == RF else RF)
    if modele == "GRU" and "LSTM" in pred:
        ref = "LSTM"
    if modele == "LSTM" and "MLP" in pred:
        ref = "MLP"
    a, b = st.columns([3, 1], vertical_alignment="center")
    a.markdown(
        "**" + ("Résultats de l’essai" if locaux else "Résultats de référence") + "** · " + nom
    )
    b.button(
        "Comparer",
        icon=":material/compare_arrows:",
        key="voir_bench",
        width="stretch",
        on_click=choisir,
        args=(nom, ref),
    )
    cartes(
        ("MAE", fr(r.MAE, 6), "Erreur absolue moyenne"),
        ("RMSE", fr(r.RMSE, 6), "Racine de l’erreur quadratique moyenne"),
        (
            "Direction correcte",
            fr(r[DIRECTION]) + " %",
            f"{int(r['Sens correct'])} sur {len(base)} séances",
            VERT,
        ),
        ("Score équilibré", fr(r[EQUILIBRE]) + " %", "Poids égal aux hausses et baisses", BLEU),
    )


def entrainement(base, pred, sources, lancer):
    groupes = list(FAMILLES)
    if "groupe_b02" not in SS:
        SS["groupe_b02"] = SS.get("groupe_memo", groupes[-1])
    groupe = st.radio(
        "Famille de modèles",
        groupes,
        horizontal=True,
        key="groupe_b02",
        label_visibility="collapsed",
        captions=[f"{len(v)} modèles" for v in FAMILLES.values()],
    )
    SS["groupe_memo"] = groupe
    modeles = FAMILLES[groupe]
    rappels = SS.setdefault(
        "modeles_memo", {"Réseaux de neurones": "GRU", "Arbres": RF, "Régressions": "Ridge"}
    )
    if SS.get("modele_atelier") not in modeles:
        SS["modele_atelier"] = rappels.get(groupe, modeles[0])
    with st.container(border=True, key="atelier_b02"):
        m = st.radio(
            "Modèle à entraîner",
            modeles,
            horizontal=True,
            key="modele_atelier",
            label_visibility="collapsed",
        )
        rappels[groupe] = m
        reglage(m)
        lancer(groupe, m)
        if m in ("MLP", "XGBoost"):
            cle = "mlp_mode" if m == "MLP" else "mode_xgb"
            if cle in SS:
                SS.setdefault("modes_b02", {})[cle] = SS[cle]
    mem = en_memoire(SS, base)
    apercu(base, pred, mem, m)


def afficher_labo(base, pred, sources, infos, lancer):
    st.html("<style>" + (DOSSIER / "atelier.css").read_text(encoding="utf8") + "</style>")
    nb_ref = len(pred)
    a, b = st.columns([2, 1], vertical_alignment="center")
    zone = a.radio(
        "Espace des modèles", NAV, key="zone_b02", horizontal=True, label_visibility="collapsed"
    )
    if zone == NAV[0]:
        entrainement(base, pred, sources, lancer)
    mem = en_memoire(SS, base)
    for nom, e in mem.items():
        pred[nom] = e["previsions"]
        sources.setdefault(nom, e.get("source_b02", "Essai en mémoire · " + famille(nom)))
        e.setdefault("source_b02", sources[nom])
    b.html(
        f'<div class="b02-inventaire">{nb_ref} références &nbsp;·&nbsp; <b>{len(mem)} essai{"s" if len(mem)!=1 else ""}</b> &nbsp;·&nbsp; {len(base)} prévisions</div>'
    )
    if zone == NAV[1]:
        benchmark(base, pred, sources, infos, mem)
    elif zone == NAV[2]:
        essais(base, pred, mem)

"""Descriptions des estimations affichées dans le laboratoire B02."""

from html import escape
from math import sqrt
import re


def nombre(x, precision):
    return f"{x:.{precision}f}".replace(".", ",")


def retard(n):
    return "de la séance précédente" if n == 1 else f"d’il y a {n} séances"


def variable_lineaire(nom):
    """Les décalages des variables se comptent à partir du jour de décision."""
    actif, _, variable = nom.partition("_")
    titre = "d’IWM" if actif == "IWM" else "de SPY"
    if variable == "Return_Current":
        return f"Rendement {titre} le jour de la décision."
    nature, _, n = variable.partition("_")
    if not n.isdigit() or actif not in ("IWM", "SPY"):
        return "Poids de cette variable standardisée dans la prévision."
    if nature == "Lag":
        return f"Rendement {titre} {retard(int(n))}."
    libelle = {"MA": "Moyenne", "Vol": "Écart-type", "Momentum": "Somme"}.get(nature)
    if libelle:
        return f"{libelle} des rendements {titre} sur les {n} dernières séances."
    return "Poids de cette variable standardisée dans la prévision."


def decrire(famille, nom, valeur):
    """Produire le nom lisible et une phrase pour la valeur réellement estimée."""
    if famille in ("OLS", "Ridge", "Lasso", "Elastic Net"):
        if nom == "intercept":
            return nom, "Prévision quand les 30 variables sont à leur moyenne d’entraînement."
        return nom, variable_lineaire(nom)
    if nom == "const":
        return nom, f"Rendement journalier moyen estimé pour IWM, soit {nombre(100*valeur, 4)} %."
    if nom == "intercept":
        return nom, "Terme fixe de l’équation, auquel s’ajoutent les contributions variables."
    if nom == "sigma2":
        texte = "Variance des erreurs de prévision à une séance."
        if valeur >= 0:
            texte += f" Leur écart-type estimé est de {nombre(100*sqrt(valeur), 2)} %."
        return nom, texte
    if famille == "SARIMAX" and nom in ("x1", "SPY_Return_lag1"):
        effet = nombre(valeur, 3)
        if valeur > 0:
            effet = "+" + effet
        return (
            "SPY_Return_lag1",
            f"Pour 1 point de plus sur le rendement de SPY à la séance précédente, la prévision d’IWM varie de {effet} point, les autres termes restant fixes.",
        )
    match = re.fullmatch(r"(ar|ma)\.(S\.)?L([1-9][0-9]*)", nom)
    if match:
        type_, saison, n = match.groups()
        objet = "de l’erreur de prévision"
        if type_ == "ar":
            objet = "du rendement d’IWM"
            if famille == "SARIMAX":
                objet = "du rendement d’IWM"
        poids = "Poids saisonnier" if saison else "Poids"
        precision = (
            ", après prise en compte de SPY" if famille == "SARIMAX" and type_ == "ar" else ""
        )
        return nom, f"{poids} {objet} {retard(int(n))}{precision}."
    return nom, "Paramètre estimé sur les données d’entraînement."


STYLE = """
<style>
.b02-coeff {border:1px solid #dbe4ee;border-radius:10px;background:white;overflow:auto;max-height:440px}
.b02-coeff table {width:100%;border-collapse:separate;border-spacing:0;color:#18304a;font-size:14px;line-height:1.42}
.b02-coeff th,.b02-coeff td {padding:10px 14px;text-align:left;vertical-align:middle;border:none;border-bottom:1px solid #e6ebf1;white-space:normal}
.b02-coeff thead th {background:#eff5f8;color:#355068;font-size:13px;position:sticky;top:0;z-index:1}
.b02-coeff tbody th {color:#076b61;font-weight:600;overflow-wrap:anywhere;width:21%}
.b02-coeff tbody td:nth-child(2),.b02-coeff thead th:nth-child(2) {text-align:right;font-variant-numeric:tabular-nums;width:17%;white-space:nowrap}
.b02-coeff tr:last-child>* {border-bottom:none}
.b02-coeff tbody tr:hover {background:#f1faf7}
@media(max-width:700px){
.b02-coeff th,.b02-coeff td{padding:8px 9px;font-size:13px}
.b02-coeff tbody tr {display:grid;grid-template-columns:1fr auto;padding:4px 0;border-bottom:1px solid #e6ebf1}
.b02-coeff thead{display:none}
.b02-coeff tbody tr>*{width:auto!important;border:none}
.b02-coeff tbody td:last-child{grid-column:1/-1;padding-top:0}
}
</style>
"""


def tableau_coefficients(famille, parametres):
    # Retour à la ligne pour garder les explications lisibles sur petit écran.
    lignes = []
    for nom, valeur in parametres.items():
        libelle, texte = decrire(famille, nom, valeur)
        lignes.append(
            f'<tr><th scope="row">{escape(libelle)}</th>'
            f"<td>{nombre(valeur,8)}</td><td>{escape(texte)}</td></tr>"
        )
    return (
        STYLE
        + '<div class="b02-coeff" tabindex="0"><table aria-label="Coefficients de '
        + escape(famille)
        + '"><thead><tr><th scope="col">Paramètre</th>'
        '<th scope="col">Estimation</th><th scope="col">Interprétation</th>'
        "</tr></thead><tbody>" + "".join(lignes) + "</tbody></table></div>"
    )

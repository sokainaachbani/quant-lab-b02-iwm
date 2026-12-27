# D07 · Diagnostic de volatilité d’IWM

Cette extension complète la version contenant « VaR et ES », « Calcul pas à pas » et « Volatilité glissante ». Elle conserve les prévisions enregistrées et le backtest. Elle utilise les CSV locaux et laisse le jeu Test à l’écart.

## Installation

1. Arrêter Streamlit avec Ctrl+C.
2. Extraire le ZIP à la racine du projet. Fusionner les dossiers ui_b02 et tests. Deux fichiers existants sont mis à jour. Dans app.py, la période du diagnostic apparaît dans la barre latérale. Dans ui_b02/vue_risque.py, la quatrième vue apparaît. Conserver et fusionner les modifications personnelles éventuelles.
3. Depuis l’environnement Python du projet, exécuter les commandes suivantes. SciPy est utilisé pour la loi du chi-deux. Les tests requièrent pytest et statsmodels.

```powershell
python -m pytest -q tests/test_d07_arch_lm.py
python -m streamlit run app.py
```

## Parcours de démonstration

- Dans Risque, ouvrir Diagnostic de volatilité. Garder Train et activer le zoom de Regroupements. Du 5 mars au 1er avril 2020, 17 rendements sur 20 atteignent au moins 2 % en valeur absolue. Le repérage de cette fenêtre utilise toute la période a posteriori. Ne pas l’utiliser comme signal de trading.
- Ouvrir Autocorrélations. Au retard 2, les rendements d’IWM sur Train ont une autocorrélation de 0,1174 et leurs carrés de 0,5164. Chaque point compare des observations distantes de deux séances. Le carré conserve l’amplitude des mouvements dans les deux sens. Les repères sont individuels et approximatifs.
- Dans Test ARCH-LM, garder 10 retards et 5 %. Ouvrir le calcul puis les résidus. Basculer ensuite sur Validation. Le seuil statistique de 5 % concerne ce test, indépendamment du niveau de confiance de la VaR.

## Origine et limites des séries

Sur Train, les 1 257 rendements du D02 incluent la première valeur déjà calculée dans le fichier. Un AR(10) avec constante est ajusté par moindres carrés sur cette période pour modéliser la moyenne. Dix séances servent à initialiser les retards. Les 1 247 résidus restants sont internes à l’ajustement. Ce choix pédagogique correspond à deux semaines de cotation environ. Il ne reconstitue pas les erreurs d’entraînement de la forêt. Les résidus du modèle de moyenne ont été contrôlés sur ce jeu par le test de Ljung-Box à 20 retards avec une correction de 10 paramètres autorégressifs (p ≈ 0,9924).

Sur Validation, les 501 réalisations sont alignées sur les dates cibles de B02_RF_GARCH_validation.csv. L’erreur est le rendement logarithmique réalisé moins la prévision de la forêt. La standardisation divise cette erreur par le sigma GARCH prévu pour la même séance. Les deux périodes et les deux modèles de moyenne diffèrent. On ne peut donc pas attribuer la différence des résultats entre Train et Validation à GARCH.

## Lire le test

Pour q retards, on régresse le carré du résidu sur une constante et les q carrés précédents. H₀ suppose que les q coefficients des retards sont tous nuls. La statistique utilisée est (N − q − correction) × R². La correction de 11 correspond aux coefficients ajustés sur Train, constante comprise. La correction vaut zéro pour les erreurs hors échantillon. Les p-values sont asymptotiques. Le test est exploratoire lorsqu’on varie les réglages.

| Série | LM à 10 retards | p-value | Au seuil de 5 % |
|---|---:|---:|---|
| AR(10) sur Train | 327,1739 | 2,758 × 10⁻⁶⁴ | Rejet |
| Forêt en validation | 8,1980 | 0,6095 | Non-rejet |
| Forêt après standardisation | 9,5505 | 0,4808 | Non-rejet |

Le rejet sur Train motive l’exploration d’une variance conditionnelle variable. Il ne détermine pas l’ordre du modèle. En validation, les erreurs brutes ne montrent déjà pas d’effet détectable à ce réglage. On ne peut donc pas conclure que GARCH a éliminé un effet ARCH. Pour juger de la qualité de la prévision de risque, il faut des contrôles complémentaires.

## Repères méthodologiques

- [Statsmodels, test d’Engle](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html)
- [Statsmodels, fonction d’autocorrélation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.acf.html)
- [MathWorks, diagnostic des résidus](https://www.mathworks.com/help/econ/residual-diagnostics.html)

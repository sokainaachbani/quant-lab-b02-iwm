# B02 · Atelier ARCH(1)

## Installation

Utiliser la version du D07 qui contient déjà le diagnostic de volatilité. Arrêter Streamlit, puis fusionner les dossiers ui_b02 et tests avec ceux du projet, à côté de app.py. Les fichiers ui_b02/vue_risque.py et ui_b02/diagnostic_arch.py sont mis à jour. Si vous les avez personnalisés, comparer avant de les remplacer. Le calcul de l’AR(10) du diagnostic est partagé avec l’atelier.

Depuis le terminal PowerShell du projet, dans l’environnement virtuel habituel, exécuter les commandes suivantes.

```powershell
python -m pytest -q tests/test_d07_arch_un.py
python -m streamlit run app.py
```

L’atelier utilise SciPy, NumPy, pandas, Streamlit et Plotly. La bibliothèque arch n’est pas requise. Aucun téléchargement de prix ni aucune lecture du jeu Test. Les CSV du D06 et les résultats du backtest restent inchangés.

## Démonstration

1. Ouvrir Risque, puis Modèles de volatilité et cliquer sur « Entraîner ARCH(1) ». Déplier le détail des paramètres.
2. Dans « Calcul par séance », reprendre le 18 décembre 2024. Le rendement de −4,5282 % diffère du rendement anticipé de +0,0844 %. L’erreur de −4,6126 % représente 82,9 % de la variance prévue pour le 19 décembre. La racine carrée de cette variance donne une volatilité de 3,1450 %.
3. Cliquer sur « Préc. » puis « Résidus standardisés ». Le 17 décembre, le modèle prévoyait une volatilité de 1,5021 % pour le 18. L’erreur observée le 18 représente donc −3,0708 écarts-types prévus. Elle ne pouvait entrer dans la prévision que le soir du 18.
4. Dans « Simuler un choc », comparer −5 %, zéro et +5 %. Les deux chocs de même amplitude conduisent à 3,3654 % à J+1. Sans surprise, le minimum vaut √ω. Les points à J+2 et au-delà représentent la racine de la variance prévue de chaque innovation future. Ils ne représentent ni une trajectoire réalisée, ni une volatilité cumulée sur dix jours.
5. Dans « Volatilités », cocher la référence RF + ARCH(1) du D06. L’axe horizontal est la date de décision. La volatilité historique inclut les vingt derniers rendements à cette date. Les prévisions visent la séance suivante. Le 18 décembre, on lit respectivement 1,3564 % pour l’historique, 3,1450 % pour AR + ARCH et 2,9076 % pour RF + ARCH. Le calcul du D06 utilise une autre moyenne. Cette comparaison visuelle ne classe pas la qualité des modèles.

## Estimation et chronologie

- Le modèle pédagogique de rendement AR(10) avec constante est ajusté par moindres carrés sur les 1 257 rendements 2018–2022. Dix retards laissent 1 247 résidus.
- ARCH(1) prend le premier résidu comme condition initiale. Les 1 246 couples consécutifs permettent de minimiser la moyenne des termes (log h + ε²/h) / 2, où h = ω + α × erreur précédente au carré. L’optimisation gaussienne par quasi-vraisemblance utilise trois points de départ. Les contraintes numériques imposent ω > 0 et 0 ≤ α ≤ 0,999999. Les deux étapes sont estimées séparément.
- Les paramètres restent fixes pour les 501 décisions de validation. Les nouvelles clôtures observées alimentent les retards à mesure qu’elles deviennent disponibles. Pour l’erreur de la première décision du 3 janvier 2023, les rendements précédents proviennent de fin 2022.
- Le choc du jour εₜ est le rendement réalisé moins la moyenne prévue pour le jour t. La variance de l’innovation à la prochaine séance est hₜ₊₁ = ω + α εₜ². Dans le simulateur, les horizons ultérieurs utilisent h suivant = ω + α h précédent. Le niveau de long terme de la variance est ω / (1 − α).
- La colonne Z divise l’erreur de la séance cible par la volatilité prévue à la décision précédente. Les barres au-delà de ±2 sont un repère descriptif. Dans le test ARCH-LM à 10 retards, les p-values sont proches de 0,4802 avant et 0,4647 après standardisation. Au seuil de 5 %, aucune des deux séries ne permet de rejeter l’absence d’effet ARCH à ces retards.
- Les CSV restent en décimal. Le fichier facultatif reports/risk_ml/volatilite_validation.csv fournit la référence enregistrée. L’essai local ne remplace pas les modèles de la stratégie.

## Références

- [ARCH et sa variance conditionnelle](https://arch.readthedocs.io/en/latest/univariate/generated/arch.univariate.ARCH.html)
- [Prévisions à plusieurs horizons et alignement des dates](https://arch.readthedocs.io/en/latest/univariate/forecasting.html)

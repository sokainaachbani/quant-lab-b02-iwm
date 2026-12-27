# D07 · Étape 5.4.1 · Régressions linéaires

Dans **Modèles**, ouvrir le premier panneau, choisir OLS et cliquer sur **Entraîner OLS**. Le menu « Modèle étudié » sélectionne l’essai. « Comparer avec » sélectionne la régression du D05 si son export est disponible, sinon la moyenne historique.

L’écart maximal mesure la plus grande différence absolue entre deux prévisions de la même séance. Il est affiché en unités décimales, parfois en notation scientifique. Un écart inférieur à 0,00000001 passe le contrôle de reproduction. Pour juger la précision face aux rendements observés, lire les colonnes MAE et RMSE dans « Classement ».

## Comprendre les quatre essais

| Modèle | Réglage D05 arrondi | Question à explorer |
| --- | --- | --- |
| OLS | Sans pénalité | Que prévoit la régression quand elle minimise seulement la somme des erreurs au carré ? |
| Ridge | α ≈ 93 481,81 | Que deviennent les poids lorsqu’on augmente la pénalisation ? |
| Lasso | α ≈ 0,00244379 | Combien de coefficients restent non nuls ? |
| Elastic Net | α ≈ 0,00389720 et part L1 de 75,35 % | Quelles variables gardent un poids en combinant les deux pénalités ? |

L’application lit les valeurs complètes de `models/optimized/frozen_models_manifest.json`. Elle réentraîne les modèles avec leurs réglages enregistrés, sans relancer Optuna. Les tests comparent les paramètres à `results/optimization/best_params.csv` et les 501 prévisions de chaque famille à `reports/risk_ml/volatilite_validation.csv`. La colonne « Prevision » du sous-ensemble GARCH(1,1) fournit une seule série de rendements par modèle.

Avec le D05 fourni, Lasso conserve uniquement le poids de SPY_Lag_5 en plus de l’intercept. Elastic Net ramène tous les poids à zéro et prévoit toujours la moyenne des cibles de Train. Les deux modèles donnent 262 bonnes directions, mais leurs prévisions diffèrent.

Pour retrouver le curseur Ridge, cocher « Essayer un autre α » et cliquer sur « Entraîner Ridge ». Avec α = 1 000, on obtient 237 directions correctes, contre 258 avec le réglage du D05. Les conventions de calcul de la pénalité diffèrent entre Ridge et Lasso. Comparer les valeurs d’α au sein d’une même famille.

## Lire les coefficients

La colonne « Estimation » donne le poids de chaque variable standardisée. L’intercept est la prévision lorsque toutes les variables se trouvent à leur moyenne de Train. Les autres lignes sont triées par valeur absolue du poids. « Masquer les coefficients nuls » conserve toujours l’intercept.

Pour IWM et SPY, le momentum sur 5, 10 et 20 séances est la somme des rendements de la fenêtre, donc un multiple de la moyenne mobile correspondante. Les 30 colonnes restent présentes pour permettre la comparaison. Plusieurs répartitions des poids peuvent donner les mêmes prévisions OLS. Un seul poids ne démontre pas une relation de cause à effet.

## Données et vérification

Les variables de la séance t servent à prévoir le rendement logarithmique de t à la séance suivante. L’application ajuste le centrage, la réduction et la régression uniquement sur les 1 237 observations Train. Elle évalue les prévisions sur les 501 paires de dates de Validation. Les cibles de Validation servent aux contrôles et aux scores. Les essais restent en mémoire, à raison d’un par famille. Ils ne changent ni les modèles enregistrés, ni les résultats D06. Aucun accès au jeu Test.

Depuis la racine du projet après extraction sur la version qui affiche déjà les interprétations des coefficients

```powershell
python -m pytest -q tests/test_d07_lineaires.py
python -m ui_b02.verifier
python -m streamlit run app.py
```

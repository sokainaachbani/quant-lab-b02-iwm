# D07 · Étape 5.1 · Laboratoire de modèles

Extraire le complément à la racine du projet qui contient déjà la page Marché. Le seul fichier existant remplacé est `ui_b02/validation.py`. La vue Modèles est désormais définie dans `laboratoire.py`. Les trois fonctions Risque, Stratégie et Backtest conservent leur code initial.

## Premier parcours

1. Dans Modèles, comparer Random Forest et Moyenne historique. Sur la validation gelée, on retrouve respectivement 266 et 262 bonnes directions sur 501. Cet écart seul ne permet pas de conclure à la rentabilité.
2. Dans Prévisions, cliquer sur Observé dans la légende pour voir plus facilement les petites variations des prévisions. Dans Résidus, un écart positif signifie que le rendement observé dépasse celui annoncé.
3. Dans Classement, privilégier une petite MAE ou RMSE pour la précision numérique et une grande proportion de signes corrects pour la direction. Le modèle qui prévoit toujours zéro est évalué avec la convention du D05, qui compare exactement les signes. Il sert surtout à comparer les erreurs.
4. Dans Journal, repérer la décision du 3 janvier 2023 et sa réalisation du 4 janvier. Le CSV exporté conserve ces deux dates. Les graphiques sont en pourcentages et les erreurs du tableau en unités décimales.
5. Ouvrir Entraîner un modèle, sélectionner α = 1 000 et cliquer sur Entraîner Ridge. Choisir ensuite l’essai dans Modèle étudié. Cet exemple est volontairement léger. Les 30 colonnes du D05 sont sélectionnées par leur nom. Le centrage, la réduction et la régression sont ajustés uniquement sur Train. Les essais restent en mémoire et ne modifient pas la stratégie du D06.

## Origine des chiffres

- Les 502 clôtures de validation servent à calculer 501 rendements logarithmiques, soit log du prix suivant divisé par le prix actuel. La clé du rapprochement est la date cible. Aucun accès au jeu Test.
- Random Forest provient de `reports/risk_ml/B02_RF_GARCH_validation.csv`. Les cinq références proviennent de `results/ml/baselines/baselines_validation_predictions.csv` ou, à défaut, sont calculées à partir des lignes ML du D05.
- ARIMA, SARIMA et SARIMAX utilisent les fichiers de validation de `reports/econometrics/results` si disponibles. Leur colonne Date correspond à la date cible. La première réalisation est exclue de la comparaison commune.
- Les exports `volatilite_validation.csv` et `var_es_validation.csv` dans `reports/risk_ml` sont essayés dans cet ordre pour les autres séries. Ils doivent contenir Modele, Date, Target_Date et Prevision. Quand le champ Risque existe, la variante GARCH(1,1) est retenue pour éviter de compter deux fois le même modèle. La prévision Random Forest doit être cohérente avec le fichier D06.
- Les données de Ridge proviennent de `data/processed/ml_splits/train_features.csv` et `validation_features.csv`. L’entraînement des autres familles n’est pas encore intégré. Ouvrir Sources et contrôles pour identifier les fichiers retenus ou écartés.

## Vérifications

Depuis la racine du dépôt dans PowerShell

```powershell
python -m pytest -q tests/test_d07_modeles.py
python -m ui_b02.verifier
python -m streamlit run app.py
```

Les huit tests comprennent un essai de format multi-modèles sur données contrôlées. Vérifier aussi les noms affichés dans Classement sur le dépôt complet.

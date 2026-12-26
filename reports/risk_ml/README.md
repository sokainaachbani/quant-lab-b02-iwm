# B02 · IWM — Risque des prévisions D05 et données pour D06

## Démarrer le backtest de validation

Le fichier [B02_RF_GARCH_validation.csv](B02_RF_GARCH_validation.csv) contient les 501 décisions possibles du 3 janvier 2023 au 30 décembre 2024. Le rendement prévu vient de Random Forest et la volatilité de GARCH(1,1). Le fichier est prêt à lire après récupération du dépôt. Les calculs de risque ne nécessitent aucune nouvelle optimisation.

| Champ | Information disponible après clôture |
|---|---|
| Date | Séance de décision, après la clôture |
| Target_Date | Séance suivante, première ouverture possible pour exécuter l’ordre |
| Prevision | Rendement logarithmique prévu de clôture à clôture |
| Sigma | Écart-type prévu de l’erreur de rendement, sur une séance |
| VaR_95, VaR_99 | Seuils de perte prévus aux deux niveaux de confiance |
| ES_95, ES_99 | Pertes moyennes prévues au-delà de chaque seuil |
| IWM_Vol_20 | Volatilité historique sur 20 séances, connue à la clôture de Date |
| Regime | High si IWM_Vol_20 dépasse la médiane de Train, Low sinon |

Les rendements, volatilités et pertes sont en décimal. Par exemple, 0,02 représente 2 % en unités de rendement logarithmique. La médiane de Train est d’environ 1,3513 %. La validation comprend 178 décisions en régime High et 323 en régime Low. Comparer les résultats nets et le turnover par régime en conservant ce seuil.

### Calendrier d’une transaction

1. À la clôture de Date, calculer le signal et la fraction cible du portefeuille à partir des informations déjà connues.
2. À l’ouverture de Target_Date, utiliser IWM_Open dans [le fichier des prix de validation](../../data/processed/econometric_splits/validation.csv) pour simuler l’exécution. La colonne Date des prix correspond à Target_Date de la prévision.
3. Valoriser les positions à la clôture avec IWM_Close. Seules les parts déjà détenues pendant la nuit bénéficient ou subissent la variation entre la clôture précédente et l’ouverture. Une nouvelle position ouverte le matin ne reçoit que le rendement depuis son exécution.

Exemple pour la première ligne du CSV, le signal est calculé après la clôture du 3 janvier 2023. Le premier ordre possible s’exécute le 4 janvier à l’ouverture. Les prix de cette séance restent hors des variables de décision.

Le D06 doit préciser les règles d’entrée, de sortie et de dimensionnement. Le cadre commun prévoit 100 000 USD virtuels, une exposition longue comprise entre 0 et 100 %, 0,05 % de frais et 0,05 % de glissement par côté, puis un scénario à coûts doublés. Comparer la stratégie au cash et au buy-and-hold sur les mêmes séances. Documenter les règles avant l’évaluation finale sur Test.

## Méthode et résultats sur Validation

Les hyperparamètres sélectionnés sur Train sont lus dans le manifeste D05. Cinq blocs chronologiques à fenêtre croissante produisent 1 030 erreurs pour chacun des 11 modèles à partir des 1 237 lignes de Train. Ces erreurs servent à calibrer le risque. Le choix des hyperparamètres sur l’ensemble de Train limite leur indépendance vis-à-vis de la sélection.

ARCH-LM détecte des effets ARCH dans les 11 séries au seuil de 5 %. ARCH(1) et GARCH(1,1) sont estimés avec innovations de Student standardisées. Les calculs internes de variance utilisent les rendements multipliés par 100. Les coefficients restent fixes pendant la validation. À chaque clôture, la nouvelle erreur connue actualise la variance du lendemain. La prévision du 30 décembre 2022 et le rendement du 3 janvier 2023 assurent la transition entre les deux périodes.

| Comparaison | ARCH(1) | GARCH(1,1) |
|---|---:|---:|
| Deux tests de variance non rejetés sur Train à 5 % | 0/11 | 11/11 |
| QLIKE le plus faible pour la même série d’erreurs en validation | 0/11 | 11/11 |
| Couverture de la VaR 95 % non rejetée par Kupiec | 0/11 | 11/11 |
| Couverture de la VaR 99 % non rejetée par Kupiec | 1/11 | 11/11 |

Le diagnostic de variance combine ARCH-LM et Ljung-Box sur les carrés des résidus standardisés, à 10 retards. Pour OLS avec GARCH, Ljung-Box détecte encore une autocorrélation des résidus standardisés eux-mêmes (p ≈ 0,004). La MAE de volatilité utilise la valeur absolue de l’erreur comme approximation.

Random Forest arrive en tête du [classement D05](../../results/ml/comparison/ranking_validation.csv) pour la MAE et la RMSE sur Validation. Son QLIKE passe de −7,6367 avec ARCH à −7,6808 avec GARCH. Ce couple est proposé pour développer D06. Sa rentabilité nette reste à mesurer.

| Random Forest avec GARCH | Attendus | Observés | p de Kupiec | Perte moyenne lors des dépassements | ES moyenne ces jours-là |
|---|---:|---:|---:|---:|---:|
| VaR 95 % | 25,05 | 21 | 0,39366 | 2,682 % | 2,627 % |
| VaR 99 % | 5,01 | 6 | 0,66638 | 3,287 % | 3,360 % |

Kupiec porte sur la fréquence des dépassements. Leur indépendance reste à étudier. La comparaison de l’ES avec les pertes observées est descriptive, surtout avec six dépassements à 99 %. La validation a servi à choisir le candidat. Toute conclusion sur sa robustesse doit tenir compte de cette sélection.

## Reproduction

Depuis la racine du projet, utiliser l’environnement Python du D05 avec les dépendances de requirements.txt, les données préparées et les modèles optimisés déjà sauvegardés. Pour vérifier les résultats fournis sans recalculer les modèles, exécuter la commande suivante.

```powershell
python -m pytest -q tests
```

Pour régénérer les dix CSV de ce dossier, exécuter les modules dans cet ordre. La première commande réentraîne les modèles sur les blocs de Train et réutilise les hyperparamètres D05. Les huit scripts utilisent Train et Validation.

```powershell
python -m src.risk_ml
python -m src.run_arch_ml
python -m src.run_garch_ml
python -m src.diagnose_garch_ml
python -m src.forecast_volatility_ml
python -m src.calculate_var_es_ml
python -m src.backtest_var_ml
python -m src.prepare_d06
```

| Étape | Fichiers produits |
|---|---|
| Erreurs chronologiques et test initial | [residus_train.csv](residus_train.csv), [arch_lm_train.csv](arch_lm_train.csv) |
| Ajustement et diagnostics | [parametres_train.csv](parametres_train.csv), [residus_standardises_train.csv](residus_standardises_train.csv), [diagnostics_train.csv](diagnostics_train.csv) |
| Volatilité prévue et qualité des prévisions | [volatilite_validation.csv](volatilite_validation.csv), [scores_volatilite.csv](scores_volatilite.csv) |
| VaR, ES et contrôle de couverture | [var_es_validation.csv](var_es_validation.csv), [backtest_var_validation.csv](backtest_var_validation.csv) |
| Données de décision D06 | [B02_RF_GARCH_validation.csv](B02_RF_GARCH_validation.csv) |

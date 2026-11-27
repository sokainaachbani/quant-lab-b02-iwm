
# LIVRABLE D05 — MACHINE LEARNING
## Prévision des rendements journaliers de l'ETF IWM
**Projet :** Trading Intelligent — Variante B02  
**Actif étudié :** IWM (iShares Russell 2000 ETF)  
**Benchmark :** SPY  
**Période d'étude :** 2018–2026  
**Période de validation :** 2023–2024  

---

# 1. Introduction

L'objectif du livrable D05 est de développer des modèles de Machine Learning capables de prévoir le rendement journalier futur de l'ETF IWM.

La prévision des rendements financiers constitue un problème complexe en raison du bruit des marchés, de la volatilité et de l'évolution des comportements des séries temporelles.

Dans ce travail, nous cherchons à exploiter les informations historiques de IWM et de SPY afin de construire des variables explicatives et d'entraîner plusieurs modèles de régression.

Nous avons étudié trois modèles :

- Ridge Regression
- Random Forest Regressor
- Multi-Layer Perceptron (MLP)

Les résultats sont comparés à plusieurs méthodes de référence (baselines) et au modèle ARIMA retenu dans le livrable économétrique.

**Problématique :**

Dans quelle mesure les modèles de Machine Learning peuvent-ils améliorer la prévision des rendements journaliers de IWM par rapport aux méthodes de référence simples et aux modèles économétriques ?

# 2. Données utilisées

Nous utilisons les rendements journaliers de deux ETF :

- **IWM :** actif cible dont nous cherchons à prévoir les rendements.
- **SPY :** benchmark utilisé comme source d'information supplémentaire.

Les données sont séparées chronologiquement en trois ensembles :

| Ensemble | Période | Observations |
|---|---|---:|
| Train | 2018–2022 | 1 237 |
| Validation | 2023–2024 | 501 |
| Test | 2025–2026 | Réservé |

Les observations des ensembles ML sont inférieures aux observations initiales à cause de la création des variables retardées et des indicateurs calculés sur des fenêtres glissantes.

**Important :** le jeu Test n'a pas été utilisé pour entraîner les modèles ni pour sélectionner les hyperparamètres. Il est conservé pour une évaluation finale indépendante.

# 3. Feature Engineering

## 3.1 Objectif

Le Feature Engineering consiste à transformer les données historiques en variables explicatives exploitables par les algorithmes de Machine Learning.

Nous avons construit 30 features à partir des rendements de IWM et SPY.

## 3.2 Types de variables

| Famille | Description |
|---|---|
| Rendements courants | Rendements disponibles à la date courante de IWM et SPY |
| Lags | Rendements historiques décalés |
| Moving Averages | Moyennes mobiles sur 5, 10 et 20 séances |
| Rolling Volatility | Volatilité calculée sur 5, 10 et 20 séances |
| Momentum | Mesures de dynamique sur 5, 10 et 20 séances |

### Exemples de variables

- `IWM_Return_Current`
- `SPY_Return_Current`
- `IWM_Lag_1`
- `SPY_Lag_5`
- `IWM_MA_20`
- `SPY_Vol_10`
- `IWM_Momentum_5`

Au total, le dataset contient 30 variables explicatives.

## 3.3 Variable cible

La variable `Target` représente le rendement futur de IWM à prévoir.

Les variables explicatives sont construites à partir des informations disponibles à la date de prévision, tandis que la cible correspond au rendement de la séance suivante.

La colonne `Target_Date` permet de suivre explicitement la date à laquelle le rendement cible est observé.

# 4. Préparation et normalisation des données

Nous avons utilisé un découpage chronologique afin d'éviter toute fuite d'information entre le passé et le futur.

La normalisation est réalisée avec `StandardScaler`.

La procédure est la suivante :

1. Ajustement du StandardScaler sur les données Train uniquement.
2. Transformation des données Train.
3. Transformation des données Validation avec le même scaler.
4. Conservation du jeu Test à l'écart de la sélection des modèles.

La normalisation est importante pour Ridge Regression et MLP, car ces modèles sont sensibles à l'échelle des variables.

Random Forest ne nécessite pas de normalisation, car il utilise des arbres de décision basés sur des règles de séparation.

**Prévention du Data Leakage :** les statistiques utilisées pour normaliser les données proviennent uniquement de Train.

# 5. Modèles de Machine Learning

## 5.1 Ridge Regression

Ridge Regression est une régression linéaire régularisée.

Elle ajoute une pénalité sur les coefficients du modèle afin de limiter leur amplitude et de réduire le risque de surapprentissage.

Le paramètre `alpha` contrôle la force de cette régularisation.

Plusieurs valeurs de alpha ont été testées sur Validation.

**Configuration retenue :**

- Alpha : 1000
- Nombre de features : 30
- Critère de sélection : Validation MAE

Résultats de la comparaison globale :

- MAE : 0.010101
- RMSE : 0.012975
- Directional Accuracy : 47.31 %

## 5.2 Random Forest Regressor

Random Forest est un algorithme d'ensemble qui combine plusieurs arbres de décision.

Chaque arbre produit une prédiction et le modèle agrège les résultats afin d'obtenir une prédiction finale.

Nous avons testé différentes configurations en faisant varier :

- Le nombre d'arbres (`n_estimators`).
- La profondeur maximale (`max_depth`).
- Le nombre minimal d'observations par feuille (`min_samples_leaf`).

**Configuration retenue :**

- `n_estimators = 200`
- `max_depth = 3`
- `min_samples_leaf = 5`
- `random_state = 42`

Résultats :

- MAE : 0.010005
- RMSE : 0.012891
- Directional Accuracy : 52.30 %

Random Forest est le modèle de Machine Learning le plus performant selon la RMSE parmi les trois modèles étudiés.

## 5.3 Multi-Layer Perceptron (MLP)

Le MLP est un réseau de neurones artificiel composé de couches de neurones entièrement connectées.

Il permet de modéliser des relations non linéaires entre les variables explicatives et la variable cible.

Plusieurs architectures et valeurs de régularisation ont été testées.

**Configuration retenue :**

- Hidden Layers : (64, 32)
- Alpha : 0.01
- Activation : ReLU
- Solver : Adam
- Learning Rate : 0.001
- Maximum Iterations : 500

Résultats :

- MAE : 0.028795
- RMSE : 0.038869
- Directional Accuracy : 48.70 %

Le MLP présente des erreurs nettement supérieures aux autres modèles dans cette expérience.

# 6. Baselines

Les baselines sont des méthodes simples utilisées comme références pour évaluer la valeur ajoutée des modèles de Machine Learning.

Nous avons implémenté cinq méthodes :

| Baseline | Principe |
|---|---|
| Zero Return | Prévoir un rendement nul |
| Historical Mean | Prévoir la moyenne historique calculée sur Train |
| Last Return | Utiliser le dernier rendement observé |
| Rolling Mean 5 | Moyenne des cinq derniers rendements disponibles |
| Rolling Mean 20 | Moyenne des vingt derniers rendements disponibles |

Ces méthodes permettent de vérifier si les modèles plus complexes apportent réellement une amélioration.

# 7. Métriques d'évaluation

Nous utilisons trois métriques principales.

## 7.1 MAE — Mean Absolute Error

La MAE mesure la moyenne des erreurs absolues entre les rendements réels et les rendements prédits.

Une MAE faible indique que les prédictions sont proches des valeurs réelles.

## 7.2 RMSE — Root Mean Squared Error

La RMSE mesure la racine carrée de la moyenne des erreurs au carré.

Elle pénalise davantage les erreurs importantes.

Une RMSE faible indique une meilleure précision selon cette métrique.

## 7.3 Directional Accuracy

La Directional Accuracy mesure le pourcentage de prédictions dont le signe correspond au signe du rendement réel.

Elle permet de vérifier si le modèle prévoit correctement la direction du marché.

Une Directional Accuracy de 50 % correspond approximativement à une prédiction correcte une fois sur deux.

**Remarque :** les rendements sont exprimés en décimal. Par exemple, 0.01 représente 1 %.

# 8. Comparaison globale des modèles

Nous avons comparé les modèles ML, les baselines et ARIMA(0,0,1).

Pour garantir une comparaison équitable, nous avons aligné les prédictions sur les mêmes dates cibles.

- Nombre d'observations communes : 501
- Première date cible : 2023-01-04
- Dernière date cible : 2024-12-31

## 8.1 Résultats obtenus

| Modèle | Famille | MAE | RMSE | Directional Accuracy |
|---|---|---:|---:|---:|
| Historical Mean | Baseline | 0.009989 | **0.012835** | 52.30 % |
| Zero Return | Baseline | 0.009995 | 0.012840 | N/A |
| Random Forest | ML | 0.010005 | 0.012891 | 52.30 % |
| ARIMA(0,0,1) | Économétrique | 0.009981 | 0.012912 | **53.29 %** |
| Ridge | ML | 0.010101 | 0.012975 | 47.31 % |
| Rolling Mean 20 | Baseline | 0.010272 | 0.013166 | 48.70 % |
| Rolling Mean 5 | Baseline | 0.011306 | 0.014250 | 46.11 % |
| Last Return | Baseline | 0.013923 | 0.017755 | 48.30 % |
| MLP | ML | 0.028795 | 0.038869 | 48.70 % |

La Directional Accuracy de Zero Return est indiquée N/A car une prévision constante égale à zéro ne donne aucune direction exploitable.

## 8.2 Interprétation

**Historical Mean :**

Cette baseline obtient la meilleure RMSE avec 0.012835. Elle montre qu'une méthode simple peut être très compétitive sur les rendements financiers journaliers.

**Random Forest :**

Random Forest est le meilleur modèle ML selon la RMSE, avec 0.012891. Ses performances sont très proches de Historical Mean.

**ARIMA :**

ARIMA obtient la meilleure Directional Accuracy avec 53.29 %. Il présente également la meilleure MAE globale, avec 0.009981, mais sa RMSE est légèrement supérieure à celle de Historical Mean.

**Ridge :**

Ridge présente une Directional Accuracy de 47.31 % et ne dépasse pas les meilleures baselines selon la RMSE.

**MLP :**

Le MLP présente la RMSE la plus élevée parmi les méthodes comparées. La configuration étudiée ne généralise pas correctement sur la période de validation.

**Temps de calcul et complexité :**

Le temps d'entraînement (Training_Time_Seconds) a été mesuré pour chaque configuration : la régression Ridge retenue (alpha = 1000) s'entraîne en 0,0022 s, Random Forest (200 arbres, max_depth=3) en 0,4411 s, et le MLP ((64, 32), 147 itérations) en 0,6034 s. Le MLP est ainsi ~275 fois plus coûteux en calcul que Ridge tout en affichant la plus forte erreur hors échantillon, confirmant que la complexité neuronale n'est pas justifiée sur ce jeu de données journalier.

## 8.3 Conclusion de la comparaison

Les résultats montrent que les modèles de Machine Learning ne surpassent pas systématiquement les méthodes de référence.

Random Forest fournit les meilleurs résultats parmi les modèles ML selon la RMSE, mais Historical Mean reste légèrement meilleure.

ARIMA présente une meilleure capacité directionnelle, mais sa Directional Accuracy reste modeste.

Les différences entre les meilleures méthodes sont faibles. Il n'est donc pas possible d'affirmer qu'un modèle domine clairement les autres.

# 9. Limites et difficultés

Plusieurs limites doivent être prises en considération :

- Les rendements journaliers sont fortement bruités.
- Les relations historiques peuvent évoluer dans le temps.
- Les performances directionnelles restent proches de 50 %.
- Les modèles ML n'apportent pas d'amélioration nette par rapport aux baselines.
- Le MLP présente une performance insuffisante sur la période étudiée.
- Les différences de métriques ne démontrent pas à elles seules une supériorité statistiquement significative.

Ces limites montrent que la prévision des rendements financiers à court terme reste un problème difficile.

# 10. Fichiers et implémentation

Les principaux scripts développés pour D05 sont :

| Fichier | Description |
|---|---|
| `src/features.py` | Construction des variables explicatives |
| `src/prepare_ml.py` | Préparation des données ML et normalisation |
| `src/models/baselines.py` | Implémentation des baselines |
| `src/models/ridge_model.py` | Entraînement Ridge |
| `src/models/random_forest.py` | Entraînement Random Forest |
| `src/models/mlp_model.py` | Entraînement MLP |
| `src/models/global_comparison.py` | Comparaison globale des modèles |

Principaux résultats générés :

| Fichier | Description |
|---|---|
| `results/ml/baselines/baselines_comparison.csv` | Résultats des baselines |
| `results/ml/ridge/ridge_comparison.csv` | Comparaison des configurations Ridge |
| `results/ml/random_forest/rf_comparison.csv` | Comparaison des configurations Random Forest |
| `results/ml/mlp/mlp_comparison.csv` | Comparaison des configurations MLP |
| `results/ml/global_model_comparison_validation.csv` | Résultats de comparaison globale |
| `results/ml/global_validation_predictions_aligned.csv` | Prédictions alignées sur les dates communes |

# 11. Conclusion générale du livrable D05

Dans ce livrable, nous avons développé un pipeline de Machine Learning destiné à prévoir les rendements journaliers de IWM.

Nous avons commencé par construire 30 variables explicatives à partir des rendements historiques de IWM et SPY, puis nous avons préparé les données en respectant une séparation chronologique et une normalisation ajustée uniquement sur Train.

Trois modèles ont été étudiés : Ridge Regression, Random Forest et MLP. Nous les avons comparés à cinq baselines et au modèle ARIMA(0,0,1).

Les résultats montrent que Random Forest est le modèle ML le plus compétitif selon la RMSE, avec 0.012891. Cependant, la baseline Historical Mean obtient une RMSE légèrement meilleure, de 0.012835.

De plus, la comparaison des temps de calcul montre que les modèles simples (Ridge, Random Forest) s'entraînent en une fraction de seconde, alors que le MLP consomme nettement plus de ressources sans améliorer la précision hors échantillon.

ARIMA présente la meilleure Directional Accuracy, avec 53.29 %, tandis que le MLP présente des performances nettement inférieures.

**La principale conclusion est que la complexité d'un modèle ne garantit pas une meilleure qualité de prévision.** Les baselines sont indispensables pour mesurer objectivement la valeur ajoutée des modèles de Machine Learning.

Enfin, le jeu Test a été conservé à l'écart de la sélection des modèles et des hyperparamètres afin de préserver son indépendance pour l'évaluation finale.

---

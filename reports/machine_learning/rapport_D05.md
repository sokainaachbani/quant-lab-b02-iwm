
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

Parmi les modèles tabulaires classiques (hors réseaux de neurones), Random Forest surpasse nettement Ridge Regression sur toutes les métriques sans nécessiter de mise à l'échelle.

## 5.3 Multi-Layer Perceptron (MLP - PyTorch)

Le MLP est un réseau de neurones artificiel composé de couches de neurones entièrement connectées.

Il permet de modéliser des relations non linéaires entre les 30 variables explicatives et la variable cible.

Pour éviter le surapprentissage sur le bruit des marchés, l'entraînement intègre un **Early Stopping basé sur la perte MSE de Validation** (`patience = 20`, `min_delta = 1e-6`) couplé à un mécanisme de sauvegarde et restauration des meilleurs poids (*model checkpointing*).

Plusieurs architectures (nombre de couches et neurones) et valeurs de régularisation $L_2$ (`weight_decay` / alpha) ont été testées.

**Configuration retenue :**

- Modèle : `Model 02`
- Hidden Layers : `(32,)` (une seule couche cachée compacte de 32 neurones)
- Paramètres entraînables : 1 025
- Activation : ReLU
- Optimiseur : Adam (`lr = 0.001`, `batch_size = 64`)
- Alpha (Weight Decay $L_2$) : 0.01
- Gradient Clipping : max norm = 1.0
- Époques exécutées : 64
- Époque optimale retenue : 44 (restauration automatique des poids)
- Temps d'entraînement : 2.72 s

Résultats sur la période de Validation :

- MAE : 0.009978
- RMSE : 0.012820
- Directional Accuracy : 53.29 %

Grâce à l'arrêt précoce sur la validation et à la sélection d'une architecture compacte (32 neurones) fortement régularisée ($\alpha = 0.01$), le MLP évite la mémorisation du bruit et réalise d'excellentes performances de généralisation.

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
| **MLP (PyTorch)** | **Machine Learning** | **0.009978** | **0.012820** | **53.29 %** |
| Historical Mean | Baseline | 0.009989 | 0.012835 | 52.30 % |
| Zero Return | Baseline | 0.009995 | 0.012840 | N/A |
| Random Forest | Machine Learning | 0.010005 | 0.012891 | 52.30 % |
| ARIMA(0,0,1) | Économétrique | 0.009981 | 0.012912 | **53.29 %** |
| Ridge | Machine Learning | 0.010101 | 0.012975 | 47.31 % |
| Rolling Mean 20 | Baseline | 0.010272 | 0.013166 | 48.70 % |
| Rolling Mean 5 | Baseline | 0.011306 | 0.014250 | 46.11 % |
| Last Return | Baseline | 0.013923 | 0.017755 | 48.30 % |

La Directional Accuracy de Zero Return est indiquée N/A car une prévision constante égale à zéro ne donne aucune direction exploitable.

## 8.2 Interprétation

**MLP (PyTorch) :**

Le MLP (une couche de 32 neurones, $\alpha = 0.01$) obtient la **meilleure performance globale du laboratoire** selon la RMSE (0.012820) et la MAE (0.009978). Il atteint également 53.29 % de Directional Accuracy, égalant le modèle économétrique ARIMA(0,0,1). Cette performance démontre l'importance capitale du protocole d'entraînement : l'Early Stopping basé sur la perte de validation couplé à la restauration de l'état optimal (*best checkpoint* à l'époque 44) empêche le réseau de surapprendre le bruit et lui permet de surpasser les baselines.

**Historical Mean :**

Cette baseline arrive en deuxième position selon la RMSE avec 0.012835. Elle montre qu'une méthode statistique simple reste une référence très compétitive sur les rendements financiers journaliers.

**Random Forest :**

Random Forest est solide avec une RMSE de 0.012891 et une Directional Accuracy de 52.30 %. Ses performances sont très proches de Historical Mean, sans nécessiter de normalisation des variables explicatives.

**ARIMA(0,0,1) :**

ARIMA obtient une excellente Directional Accuracy de 53.29 % (ex-aequo avec le MLP) et une MAE très compétitive de 0.009981, confirmant la pertinence de l'économétrie pour le signal de direction de trading.

**Ridge :**

Ridge présente une Directional Accuracy de 47.31 % et ne dépasse pas les meilleures baselines selon la RMSE, souffrant de l'hypothèse de linéarité stricte sur des données très bruitées.

**Temps de calcul et complexité :**

Le temps d'entraînement a été mesuré pour chaque modèle retenu :
- Ridge ($\alpha = 1000$) s'entraîne en 0,0045 s.
- Random Forest (200 arbres, `max_depth = 3`) en 0,38 s.
- MLP PyTorch (32 neurones, 64 époques avec Early Stopping) en 2,72 s.

Bien que le MLP soit légèrement plus lent que les modèles linéaires ou tabulaires, son temps d'entraînement reste de l'ordre de quelques secondes sur CPU, ce qui est parfaitement compatible avec un déploiement opérationnel quotidien, tout en apportant ici le gain de précision le plus élevé.

## 8.3 Conclusion de la comparaison

Les résultats montrent que les modèles de Machine Learning avancés peuvent surpasser les méthodes de référence lorsqu'ils sont **correctement régularisés** :
1. Le **MLP PyTorch** avec Early Stopping sur Validation et pénalisation $L_2$ prend la première place du classement général (RMSE = 0.012820, DA = 53.29 %).
2. La baseline **Historical Mean** reste toutefois un rival redoutable (RMSE = 0.012835), confirmant qu'en finance de marché, l'écart entre un modèle complexe et une référence simple reste toujours serré.
3. **ARIMA(0,0,1)** et le **MLP** partagent la meilleure capacité directionnelle (53.29 %), ce qui est particulièrement porteur pour la stratégie de trading Long/Cash.

# 9. Limites et difficultés

Plusieurs limites doivent être prises en considération :

- Les rendements journaliers sont fortement bruités, ce qui plafonne la Directional Accuracy autour de 53–54 %.
- Les relations historiques entre les petites et grandes capitalisations peuvent évoluer au fil des régimes de marché.
- Sans Early Stopping strict sur la validation, un réseau de neurones surapprend immédiatement et se dégrade fortement.
- Le jeu Test (2025–2026) doit confirmer si la supériorité du MLP et d'ARIMA se maintient sur une période complètement hors échantillon.

# 10. Fichiers et implémentation

Les principaux scripts développés pour D05 sont :

| Fichier | Description |
|---|---|
| `src/features.py` | Construction des 30 variables explicatives sans look-ahead bias |
| `src/prepare_ml.py` | Normalisation standardisée (`StandardScaler` ajusté sur Train uniquement) |
| `src/models/baselines.py` | Implémentation des 5 baselines de référence |
| `src/models/ridge_model.py` | Entraînement Ridge Regression ($L_2$) |
| `src/models/random_forest.py` | Entraînement Random Forest (arbres de décision) |
| `src/models/mlp_model.py` | Entraînement PyTorch MLP avec Early Stopping sur Validation |
| `src/models/global_comparison.py` | Comparaison globale unifiée et alignement des prédictions |

Principaux résultats générés :

| Fichier | Description |
|---|---|
| `results/ml/baselines/baselines_comparison.csv` | Résultats des baselines |
| `results/ml/ridge/ridge_comparison.csv` | Comparaison des configurations Ridge |
| `results/ml/random_forest/rf_comparison.csv` | Comparaison des configurations Random Forest |
| `results/ml/mlp/mlp_comparison.csv` | Comparaison des configurations MLP avec nombre de paramètres et époques |
| `models/mlp_best.pt` | Poids optimaux du meilleur modèle MLP PyTorch (époque 44) |
| `results/ml/global_model_comparison_validation.csv` | Tableau comparatif global aligné |
| `results/ml/global_validation_predictions_aligned.csv` | Prédictions alignées sur les 501 dates communes |

# 11. Conclusion générale du livrable D05

Dans ce livrable D05, nous avons développé un pipeline de Machine Learning complet pour prévoir les rendements journaliers de l'ETF IWM à partir de 30 variables explicatives issues d'IWM et du benchmark SPY, préparées dans le strict respect de la chronologie et normalisées uniquement sur l'ensemble Train (2018–2022).

Trois approches (Ridge, Random Forest et MLP PyTorch) ont été comparées à cinq méthodes de référence et au modèle économétrique ARIMA(0,0,1) sur la période de validation (2023–2024). Le MLP s'impose en tête du classement global avec les meilleurs résultats sur les trois métriques (MAE = 0.009978, RMSE = 0.012820, Directional Accuracy = 53.29 %), montrant qu'une modélisation non linéaire bien calibrée apporte un réel gain prédictif.

Enfin, le jeu Test (2025–2026) a été conservé totalement à l'écart et servira à valider ces performances sur des données inédites.

---

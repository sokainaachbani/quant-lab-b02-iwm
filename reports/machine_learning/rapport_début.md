# LIVRABLE D05 — MACHINE LEARNING & DEEP LEARNING

## Benchmark de 11 modèles et optimisation Optuna — prévision du rendement journalier de l'ETF IWM

**Projet :** QUANT LAB — Trading Intelligent — Variante B02  
**Actif étudié :** IWM (iShares Russell 2000 ETF) — **Benchmark :** SPY  
**Données :** Yahoo Finance, `auto_adjust=True`, fréquence journalière, 2018–2026  
**Période d'optimisation :** Train 2018–2022 — **Période de comparaison :** Validation 2023–2024  
**Jeu Test 2025–2026 :** non chargé, non utilisé (réservé à l'évaluation finale)

> Tous les chiffres de ce rapport sont lus dans les fichiers produits par les scripts du dépôt
> (`results/ml/…`, `results/optimization/…`). Aucun résultat n'est estimé ou arrondi à la main
> au-delà de l'affichage (6 décimales pour les erreurs, 2 pour les pourcentages).

### Trois couches de résultats à ne pas confondre

| Couche | Protocole | Usage |
|---|---|---|
| **Historique D05 v1** | Grille + sélection (et early stopping MLP) sur **Validation** | Référence documentaire uniquement ; scores **optimistes** |
| **Pipeline optimisé (extension)** | Optuna + TimeSeriesSplit sur **Train seul** ; modèles dans `models/optimized/` | Référence pour D06 |
| **Baselines** | Prévisions naïves sans apprentissage | Point de comparaison ; Historical Mean = `mean(Target)` sur Train (clarifié après audit) |

Les scripts `src/models/ridge_model.py`, `random_forest.py` et `mlp_model.py` (leur `main()`)
sont marqués **LEGACY** : ils refusent de s'exécuter sans `ALLOW_LEGACY_D05=1` ou `--allow-legacy`.
Pour D06, utiliser exclusivement `models/optimized/`.

---

# 1. Introduction et objectifs

La première version de D05 comparait trois modèles (Ridge, Random Forest, MLP PyTorch) dont les
hyperparamètres avaient été choisis par recherche en grille **directement sur la Validation**.
Cette extension poursuit trois objectifs :

1. Élargir le benchmark à **11 modèles** répartis en trois familles (linéaire, Machine Learning,

   Deep Learning), dont deux architectures récurrentes (LSTM, GRU) travaillant sur des séquences.
2. Optimiser les hyperparamètres de 10 modèles avec **Optuna** selon un protocole qui n'utilise

   **que le jeu Train** (validation croisée temporelle), la Validation servant uniquement à
    comparer les modèles une fois figés.
3. Répondre à la question : **l'optimisation des hyperparamètres améliore-t-elle les performances

   prédictives ?** et préparer la question scientifique du projet :
    *« Une prévision de rendement exploitable survit-elle aux épisodes de turbulence des petites
    capitalisations ? »* par une première lecture par régime de volatilité (sur Validation).

# 2. Description du dataset

| Élément | Valeur |
|---|---|
| Cible | `Target` = rendement simple IWM de la séance t+1 (`IWM_Return(t+1)`) |
| Décision | après la clôture de la séance t |
| Variables explicatives | 30, toutes connues à la clôture t |
| Source des features | `data/processed/ml_splits/*_features.csv` (brutes, non normalisées) |

| Famille de variables | Variables |
|---|---|
| Rendements courants | `IWM_Return_Current`, `SPY_Return_Current` |
| Retards | `IWM_Lag_k`, `SPY_Lag_k`, k ∈ {1, 2, 3, 5, 10} |
| Moyennes mobiles | `IWM_MA_w`, `SPY_MA_w`, w ∈ {5, 10, 20} |
| Volatilité glissante | `IWM_Vol_w`, `SPY_Vol_w`, w ∈ {5, 10, 20} |
| Momentum | `IWM_Momentum_w`, `SPY_Momentum_w`, w ∈ {5, 10, 20} |

| Jeu | Dates de décision | Dates cibles | Observations |
|---|---|---|---:|
| Train | 2018-02-01 → 2022-12-29 | 2018-02-02 → 2022-12-30 | 1 237 |
| Validation | 2023-01-03 → 2024-12-30 | 2023-01-04 → 2024-12-31 | 501 |
| Test | 2025-01-02 → 2026-10-29 | 2025-01-03 → 2026-10-30 | 458 (non utilisé) |

**Contrôles d'intégrité (automatisés dans** `tests/`**) :**

- `Target(t)` est exactement égal à `IWM_Return_Current(t+1)` ; aucune cible ne franchit une
frontière de split (la dernière décision de Train vise le 2022-12-30, la première décision de
Validation est le 2023-01-03).
- Causalité des features : recalculer les variables en tronquant les données après une date d
ne modifie pas les variables à la date d.
- Le `StandardScaler` historique de `ml_ready` est exactement reproduit par un scaler ajusté sur
Train seul ; les données de Validation de `ml_ready` sont bien `scaler.transform(validation)`.

**Choix d'implémentation :** le benchmark repart des **features brutes** (`ml_splits`) et ajuste
la normalisation **à l'intérieur de chaque modèle et de chaque fold** (Pipeline scikit-learn,
scaler interne des modèles PyTorch). Les fichiers `ml_ready` ne sont plus nécessaires mais sont
conservés intacts.

# 3. Description des 11 modèles

| # | Modèle | Famille | Entrée | Normalisation | Fichier |
|---:|---|---|---|---|---|
| 1 | Linear Regression (OLS) | Linéaire | tabulaire | Pipeline | `src/models/linear_regression.py` |
| 2 | Ridge (L2) | Linéaire | tabulaire | Pipeline | `src/models/ridge_model.py` (historique + extension) |
| 3 | Lasso (L1) | Linéaire | tabulaire | Pipeline | `src/models/lasso_model.py` |
| 4 | Elastic Net (L1+L2) | Linéaire | tabulaire | Pipeline | `src/models/elastic_net.py` |
| 5 | Decision Tree | Machine Learning | tabulaire | aucune | `src/models/decision_tree.py` |
| 6 | Random Forest | Machine Learning | tabulaire | aucune | `src/models/random_forest.py` (historique + extension) |
| 7 | Gradient Boosting (scikit-learn) | Machine Learning | tabulaire | aucune | `src/models/gradient_boosting.py` |
| 8 | XGBoost | Machine Learning | tabulaire | aucune | `src/models/xgboost_model.py` |
| 9 | MLP (PyTorch) | Deep Learning | tabulaire | scaler interne | `src/models/mlp_model.py` (historique + extension) |
| 10 | LSTM (PyTorch) | Deep Learning | séquences 10/20/30 séances | scaler interne | `src/models/lstm_model.py` |
| 11 | GRU (PyTorch) | Deep Learning | séquences 10/20/30 séances | scaler interne | `src/models/gru_model.py` |

**Architecture des réseaux** (`src/models/torch_models.py`) :

- **MLP** : la classe historique `MLPRegressorTorch` est réutilisée telle quelle (couches denses ReLU).
- **LSTM / GRU** : encodeur récurrent `batch_first` (1 ou 2 couches, dropout entre couches),
dropout puis couche linéaire appliquée au dernier état caché, c'est-à-dire l'état à la clôture
de t. Ce sont des architectures compactes (6 177 à 16 673 paramètres) adaptées à environ
1 200 observations d'entraînement.
- **Protocole commun** :
  - perte MSE et optimiseur Adam ;
  - gradient clipping (norme max = 1,0) ;
  - cible standardisée avec la moyenne et l'écart-type des seuls échantillons d'entraînement ;
  - early stopping (patience = 20, au plus 200 époques) sur les **15 % les plus récents de
  l'échantillon d'entraînement**, avec restauration du meilleur checkpoint ;
  - graines Python, NumPy et PyTorch fixées à 42, et générateur dédié pour le mélange des mini-lots.

**Séquences LSTM/GRU sans fuite** (`src/models/sequence_utils.py`) :

- La séquence associée à la décision t contient les lignes de features des L séances
[t−L+1, …, t]. Chaque ligne n'utilise que l'information de sa propre clôture.
- Le panel de features est reconstruit avec `src/features.py` sur Train et Validation (le Test
n'est pas lu). Cela restaure les séances de frontière 2022-12-30 et 2024-12-31, absentes de
`ml_splits` parce que leur cible appartient au split suivant. Elles servent **uniquement de
contexte** : le panel ne contient aucune cible.
- Les 501 dates de Validation disposent ainsi d'une séquence complète, et la comparaison se fait
sur les mêmes dates que les autres modèles. Les premières dates de Train sans historique
suffisant sont exclues de l'entraînement.
- Un test vérifie que modifier le panel après la date t ne change pas la prévision faite en t.

# 4. Fondements théoriques par famille

**Modèles linéaires.** Ils prédisent \( \hat y = \beta_0 + x^\top\beta \).

- OLS minimise \( \sum (y - \hat y)^2 \) sans contrainte. Avec 30 variables très corrélées
(moyennes mobiles, momentum et retards se recouvrent), sa variance est élevée.
- Ridge ajoute \( \alpha\|\beta\|_2^2 \), qui rétrécit tous les coefficients.
- Lasso ajoute \( \alpha\|\beta\|_1 \), qui annule des coefficients (sélection de variables).
- Elastic Net combine les deux pénalités (`l1_ratio`).

Quand \( \alpha \to \infty \), ces trois modèles convergent vers la **moyenne historique de Train**.
C'est un point clé de l'interprétation ci-dessous.

**Arbres et ensembles.**

- Un arbre de décision partitionne l'espace des features par seuils successifs. Il est flexible
mais instable et sujet au surapprentissage sans contrainte de profondeur ou de taille de feuille.
- Random Forest moyenne des arbres décorrélés (bootstrap et `max_features`), ce qui réduit la variance.
- Le boosting (Gradient Boosting, XGBoost) ajoute séquentiellement de petits arbres corrigeant les
résidus, ce qui réduit le biais. XGBoost ajoute une régularisation explicite (`reg_lambda`,
`min_child_weight`) et un sous-échantillonnage des colonnes.

**Réseaux de neurones.**

- Le MLP approxime des relations non linéaires entre les 30 variables d'une même date.
- LSTM et GRU traitent une fenêtre temporelle grâce à un état récurrent muni de portes. LSTM a
trois portes et une cellule mémoire, GRU deux portes et moins de paramètres. Ils peuvent en
principe exploiter des dynamiques que les features agrégées ne résument pas.

Sur des rendements journaliers, très bruités et proches d'une marche aléatoire, le risque dominant
pour ces trois familles est la **variance** (surapprentissage du bruit) plutôt que le biais.

# 5. Méthodologie de validation temporelle

1. **Optimisation sur Train uniquement.** `TimeSeriesSplit(n_splits=5)` sur les 1 237 observations

   de Train. Chaque fold est évalué sur un bloc de 206 séances qui suit chronologiquement sa
    fenêtre d'apprentissage (fenêtres croissantes de 207, 413, 619, 825 et 1 031 observations).
2. **Normalisation par fold.** Pour chaque fold, un **nouveau** modèle est construit : le scaler

   (Pipeline, ou scaler interne des réseaux) est ajusté sur la partie apprentissage du fold, puis
    appliqué sans réajustement à la partie évaluation. Ce point est vérifié par des tests.
3. **Fonction objectif :** \( \text{Objective} = \frac{1}{5}\sum_{k=1}^{5} \text{MAE}_k \).
4. **Réentraînement final** sur l'ensemble de Train avec les meilleurs hyperparamètres.
   - Pour les modèles scikit-learn et XGBoost : ajustement standard.
   - Pour les réseaux : entraînement sur tout Train pendant un nombre d'époques égal à la médiane
   des meilleures époques des 5 folds du meilleur essai. Aucun early stopping n'est fait sur la
   Validation.
5. **Évaluation sur Validation** (501 dates communes, du 2023-01-04 au 2024-12-31) avec les mêmes

   métriques pour tous :
   - MAE, RMSE et R² ;
   - Directional Accuracy (DA), selon la convention historique : signe(réel) = signe(prévu) ;
   - pourcentage de prévisions positives ;
   - nombre de changements de position Long/Cash, qui sert d'approximation du turnover.
6. **Gel** : modèles, hyperparamètres, graines, nombre d'époques, versions des bibliothèques et

   empreintes SHA-256 sont enregistrés dans `models/optimized/frozen_models_manifest.json`.

# 6. Méthodologie Optuna

| Paramètre | Valeur |
|---|---|
| Framework | Optuna 5.1.0 |
| Objectif / direction | MAE moyenne des 5 folds / `minimize` |
| Essais | 30 par modèle optimisable (10 modèles, soit 300 essais) ; OLS n'est pas optimisé |
| Sampler | `TPESampler(seed=42, n_startup_trials=10)` |
| Validation interne | `TimeSeriesSplit`, 5 folds, Train seul |
| Stockage | SQLite `results/optimization/optuna_studies.db`, une étude `d05_<modèle>` par modèle, reprise automatique |
| Pruning | réseaux uniquement : `FoldMedianPruner(n_startup_trials=5, n_warmup_steps=1)`, valeur rapportée après chaque fold |
| Échecs | les exceptions sont capturées et enregistrées en `FAIL` ; un heartbeat marque `FAIL` un essai interrompu |

**Correction apportée au pruning (à noter).** Le `MedianPruner` standard compare la **meilleure**
valeur intermédiaire d'un essai, toutes étapes confondues, à la médiane des autres essais. Il
suppose implicitement une courbe d'apprentissage qui s'améliore. Ici, la valeur rapportée après
le fold k est la MAE moyenne des folds 1 à k. Elle dépend surtout de la volatilité des périodes
évaluées : le fold 1 (2018–2019, calme) a toujours la MAE la plus faible, si bien que la règle
standard ne prune presque jamais.

Lors d'une première exécution, les 16 essais MLP réalisés avec ce pruner n'ont donné **aucun**
essai pruné. Cette étude partielle a été supprimée et les trois études deep learning ont été
relancées avec `FoldMedianPruner`. Ce pruner hérite de `MedianPruner` mais compare la valeur
**au fold courant** à la médiane des essais terminés au même fold. Un test documente les deux
comportements. Les 7 études non deep learning n'utilisent pas de pruner et n'étaient pas
concernées.

**Reproductibilité.** L'échantillonneur et tous les modèles utilisent la graine 42, et l'exécution est
séquentielle (`n_jobs=1` côté Optuna). Deux exécutions complètes du benchmark donnent des
métriques identiques au bit près. Seule exception : le Random Forest (`n_jobs=-1`) peut différer
de l'ordre de \(10^{-17}\), à cause de l'ordre de sommation des arbres. Les temps de calcul,
eux, varient d'une exécution à l'autre.

# 7. Espaces de recherche

| Modèle | Hyperparamètres (échelle) |
|---|---|
| Ridge | `alpha` ∈ [1e-3, **1e5**] (log) |
| Lasso | `alpha` ∈ [1e-5, 10] (log) |
| Elastic Net | `alpha` ∈ [1e-5, 10] (log) ; `l1_ratio` ∈ [0,05 ; 0,95] |
| Decision Tree | `max_depth` ∈ [2, 12] ; `min_samples_split` ∈ [2, 100] ; `min_samples_leaf` ∈ [1, 100] (log) ; `max_features` ∈ [0,2 ; 1,0] |
| Random Forest | `n_estimators` ∈ [100, 500] pas 50 ; `max_depth` ∈ [2, 12] ; `min_samples_split` ∈ [2, 100] ; `min_samples_leaf` ∈ [1, 100] (log) ; `max_features` ∈ [0,2 ; 1,0] |
| Gradient Boosting | `n_estimators` ∈ [50, 500] pas 50 ; `learning_rate` ∈ [1e-3, 0,2] (log) ; `max_depth` ∈ [1, 5] ; `min_samples_leaf` ∈ [5, 100] (log) ; `subsample` ∈ [0,5 ; 1,0] |
| XGBoost | `n_estimators` ∈ [50, 500] pas 50 ; `learning_rate` ∈ [1e-3, 0,3] (log) ; `max_depth` ∈ [1, 6] ; `min_child_weight` ∈ [1, 100] (log) ; `subsample` ∈ [0,5 ; 1,0] ; `colsample_bytree` ∈ [0,3 ; 1,0] ; `reg_lambda` ∈ [1e-3, 100] (log) |
| MLP | `hidden_layers` ∈ {16, 32, 64, 32-16, 64-32} ; `learning_rate` ∈ [1e-4, 1e-2] (log) ; `weight_decay` ∈ [1e-6, 1e-1] (log) ; `batch_size` ∈ {32, 64, 128} |
| LSTM / GRU | `sequence_length` ∈ {10, 20, 30} ; `hidden_size` ∈ {16, 32, 64} ; `num_layers` ∈ {1, 2} ; `dropout` ∈ [0 ; 0,5] ; `learning_rate` ∈ [1e-4, 1e-2] (log) ; `batch_size` ∈ {32, 64, 128} |

**Écarts documentés par rapport à la consigne initiale :**

- Ridge : la borne supérieure passe de 1 000 à 100 000. La recherche historique avait retenu
alpha = 1 000, soit la borne de sa grille, et l'optimum se situe effectivement au-delà
(93 482, voir §11).
- `max_features` est cherché comme une fraction continue des 30 variables.
- `hidden_layers` est encodé sous forme de texte (« 64-32 ») pour être stocké comme catégorie Optuna.
- LSTM/GRU : `weight_decay` est fixé à 0 et n'est pas cherché (la régularisation passe par le
dropout et l'early stopping).
- Les trois fichiers d'objectifs proposés (`objective_linear/tree/dl.py`) ont été remplacés par
une fabrique unique, `src/optimization/objectives.py`, afin de garantir un protocole strictement
identique pour les trois familles.

# 8. Résultats du benchmark initial

## 8.1 Références historiques (D05 v1, conservées sans modification)

Ces trois modèles ont été **sélectionnés sur la Validation** (recherche en grille sur la MAE de
Validation), et le MLP utilisait en plus la Validation pour son early stopping. Leurs scores de
Validation sont donc **optimistes** : ce sont des scores de sélection, pas des scores hors
échantillon.

| Modèle | Hyperparamètres | MAE | RMSE | DA | R² | % prévisions > 0 | Changements de position |
|---|---|---:|---:|---:|---:|---:|---:|
| Ridge | `{"alpha": 1000.0}` | 0.010101 | 0.012975 | 47.31 % | -0.0229 | 55.89 % | 277 |
| Random Forest | `{"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 5}` | 0.010005 | 0.012891 | 52.30 % | -0.0098 | 94.01 % | 38 |
| MLP | `{"hidden_layers": "32", "learning_rate": 0.001, "weight_decay": 0.01, "batch_size": 64}` | 0.009978 | 0.012820 | 53.29 % | 0.0012 | 69.86 % | 157 |

Le nouveau code reproduit **exactement** les prévisions historiques de Ridge et Random Forest à
partir des features brutes, à 1e-12 près (test automatisé). Les fichiers historiques
(`results/ml/ridge|random_forest|mlp/`, `models/*.joblib|pt` à la racine de `models/`) n'ont pas
été modifiés. Les modèles ont été **copiés**, sans être déplacés, dans `models/initial/`.

**Scripts historiques (legacy).** Relancer `python -m src.models.ridge_model` (idem Random Forest /
MLP) est **bloqué** par défaut, car ces `main()` sélectionnent encore sur Validation. L'API
`build_model()` en bas de chaque fichier reste disponible pour le pipeline Train-only.

## 8.2 Modèles par défaut (Train seul)

Hyperparamètres par défaut des bibliothèques. Pour les réseaux, la configuration a priori est
indiquée ci-dessous. Entraînement sur Train et évaluation sur Validation. « MAE CV » désigne la
même validation croisée que celle d'Optuna.

| Modèle | Hyperparamètres | MAE CV (Train) | MAE Val. | RMSE Val. | DA Val. | R² Val. |
|---|---|---:|---:|---:|---:|---:|
| Linear Regression (OLS) | `{}` | 0.013343 | 0.010434 | 0.013395 | 47.70 % | -0.0902 |
| Ridge | `{"alpha": 1.0}` | 0.013285 | 0.010429 | 0.013389 | 47.70 % | -0.0892 |
| Lasso | `{"alpha": 1.0}` | 0.012557 | 0.009989 | 0.012835 | 52.30 % | -0.0010 |
| Elastic Net | `{"alpha": 1.0, "l1_ratio": 0.5}` | 0.012557 | 0.009989 | 0.012835 | 52.30 % | -0.0010 |
| Decision Tree | `{"max_depth": null, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0}` | 0.016966 | 0.014629 | 0.018857 | 50.30 % | -1.1608 |
| Random Forest | `{"n_estimators": 100, "max_depth": null, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0}` | 0.013080 | 0.010279 | 0.013369 | 48.90 % | -0.0860 |
| Gradient Boosting | `{"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 1, "subsample": 1.0}` | 0.013316 | 0.010081 | 0.013261 | 52.89 % | -0.0686 |
| XGBoost | `{"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0}` | 0.013933 | 0.010881 | 0.014314 | 50.10 % | -0.2451 |
| MLP | `{"hidden_layers": "64", "learning_rate": 0.001, "weight_decay": 0.0, "batch_size": 64}` | 0.012638 | 0.010037 | 0.012922 | 48.50 % | -0.0147 |
| LSTM | `{"sequence_length": 20, "hidden_size": 32, "num_layers": 1, "dropout": 0.0, "learning_rate": 0.001, "batch_size": 64}` | 0.012619 | 0.009988 | 0.012847 | 50.30 % | -0.0028 |
| GRU | `{"sequence_length": 20, "hidden_size": 32, "num_layers": 1, "dropout": 0.0, "learning_rate": 0.001, "batch_size": 64}` | 0.012759 | 0.010008 | 0.012848 | 51.30 % | -0.0031 |

Lasso et Elastic Net avec alpha = 1 annulent tous les coefficients : ils prévoient la moyenne
de Train. Leur MAE CV, 0.012557, sert donc de **référence « prévision constante »** dans la
validation croisée.

# 9. Résultats du benchmark optimisé

## 9.1 Études Optuna

| Modèle | Meilleur essai | Meilleure MAE CV | COMPLETE / PRUNED / FAIL | Meilleurs hyperparamètres |
|---|---:|---:|---|---|
| Ridge | 23 | 0.012557 | 30 / 0 / 0 | `{"alpha": 93481.80720706693}` |
| Lasso | 17 | 0.012551 | 30 / 0 / 0 | `{"alpha": 0.0024437904324257527}` |
| Elastic Net | 15 | 0.012544 | 30 / 0 / 0 | `{"alpha": 0.003897195676626485, "l1_ratio": 0.7535036687011205}` |
| Decision Tree | 11 | 0.012617 | 30 / 0 / 0 | `{"max_depth": 2, "min_samples_split": 88, "min_samples_leaf": 60, "max_features": 0.7954539672640063}` |
| Random Forest | 25 | 0.012546 | 30 / 0 / 0 | `{"n_estimators": 150, "max_depth": 6, "min_samples_split": 55, "min_samples_leaf": 99, "max_features": 0.22861730189817397}` |
| Gradient Boosting | 22 | 0.012519 | 30 / 0 / 0 | `{"n_estimators": 400, "learning_rate": 0.0011623957760545432, "max_depth": 3, "min_samples_leaf": 39, "subsample": 0.8012820608466856}` |
| XGBoost | 18 | 0.012526 | 30 / 0 / 0 | `{"n_estimators": 250, "learning_rate": 0.008621487499837821, "max_depth": 1, "min_child_weight": 1.8937557854037637, "subsample": 0.7532379680929838, "colsample_bytree": 0.6696680239343236, "reg_lambda": 14.645448648330712}` |
| MLP | 29 | 0.012564 | 20 / 10 / 0 | `{"hidden_layers": "64-32", "learning_rate": 0.002074493452423595, "weight_decay": 0.0028971386442394054, "batch_size": 32}` |
| LSTM | 10 | 0.012534 | 11 / 19 / 0 | `{"sequence_length": 20, "hidden_size": 32, "num_layers": 2, "dropout": 0.07145505237637535, "learning_rate": 0.0003656454791942192, "batch_size": 64}` |
| GRU | 11 | 0.012527 | 9 / 21 / 0 | `{"sequence_length": 30, "hidden_size": 32, "num_layers": 2, "dropout": 0.39424950953998983, "learning_rate": 0.0003138494625030811, "batch_size": 128}` |

Bilan : **300 essais, dont 250 COMPLETE, 50 PRUNED (tous en deep learning) et 0 FAIL.** La durée
cumulée des essais est d'environ 1 533 s sur CPU, dont 859 s pour le GRU. Les meilleures époques
par fold du meilleur essai sont :

| Modèle | Meilleures époques (folds 1 à 5) | Époques du réentraînement final |
|---|---|---:|
| MLP | [1, 2, 1, 1, 1] | 1 |
| LSTM | [1, 13, 1, 2, 4] | 2 |
| GRU | [27, 16, 1, 6, 8] | 8 |

## 9.2 Classement sur Validation (modèles optimisés et baselines naïves, 501 dates communes)

**Historical Mean (clarification post-audit).** La baseline canonique prédit
`mean(Target)` calculée **exclusivement sur Train** (0.00013666…), c'est-à-dire la moyenne de
la quantité à prévoir. L'ancienne définition `mean(IWM_Return_Current)` (0.00014146…) est
archivée dans `results/ml/baselines/archive_mean_current_return/` et exportée en colonne
`Historical_Mean_Legacy_Current_Return`. L'écart absolu est de 4.8e-6 ; à six décimales de MAE
les deux constantes se confondent, mais la définition canonique est maintenant alignée sur
`Target`. Conséquence : **Historical Mean et Elastic Net optimisé sont exactement identiques**
(prévision constante = intercept Elastic Net = mean(Target) Train).

| Rang MAE | Modèle | Famille | MAE | RMSE | DA | R² | % prévisions > 0 | Changements de position |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Random Forest | Machine Learning | 0.009933 | 0.012802 | 53.09 % | 0.0041 | 50.10 % | 197 |
| 2 | LSTM | Deep Learning | 0.009953 | 0.012825 | 53.09 % | 0.0006 | 96.01 % | 16 |
| 3 | GRU | Deep Learning | 0.009987 | 0.012849 | 49.70 % | -0.0032 | 48.30 % | 58 |
| 4 | Elastic Net | Linear | 0.009989 | 0.012835 | 52.30 % | -0.0010 | 100.00 % | 0 |
| 5 | Historical Mean (baseline) | Baseline | 0.009989 | 0.012835 | 52.30 % | -0.0010 | 100.00 % | 0 |
| 6 | Lasso | Linear | 0.009989 | 0.012835 | 52.30 % | -0.0011 | 100.00 % | 0 |
| 7 | Gradient Boosting | Machine Learning | 0.009990 | 0.012859 | 53.49 % | -0.0047 | 34.93 % | 170 |
| 8 | Ridge | Linear | 0.009990 | 0.012837 | 51.50 % | -0.0013 | 98.00 % | 20 |
| 9 | Zero Return (baseline) | Baseline | 0.009995 | 0.012840 | — | -0.0018 | 0.00 % | 0 |
| 10 | XGBoost | Machine Learning | 0.010007 | 0.012871 | 52.69 % | -0.0067 | 22.95 % | 147 |
| 11 | MLP | Deep Learning | 0.010024 | 0.012910 | 50.90 % | -0.0127 | 11.98 % | 88 |
| 12 | Decision Tree | Machine Learning | 0.010108 | 0.013045 | 52.89 % | -0.0341 | 98.60 % | 8 |
| 13 | Linear Regression (OLS) | Linear | 0.010434 | 0.013395 | 47.70 % | -0.0902 | 53.09 % | 210 |

Colonne « Changements de position » = `Position_Changes` : nombre de bascules du signal
binaire Long (`prévision > 0`) ↔ Cash. Ce n'est **pas** encore le turnover financier D06
(variation d'exposition × coûts 0,10 % / 0,20 % sur la valeur du portefeuille).

Sur la Validation, 52.30 % des séances sont haussières. Une stratégie « toujours Long » obtient
donc une DA de 52.30 %.

![Classement MAE](../../results/ml/comparison/figures/01_mae_ranking.png)
![RMSE](../../results/ml/comparison/figures/02_rmse_comparison.png)
![Directional Accuracy](../../results/ml/comparison/figures/03_directional_accuracy.png)

# 10. Comparaison des performances

## 10.1 Initial contre optimisé

Les gains sont calculés comme \( \text{Gain} = (\text{MAE}_{initial} - \text{MAE}_{optimisé}) / \text{MAE}_{initial} \times 100 \).
Un gain positif est une amélioration.

| Modèle | MAE historique | MAE défaut | MAE optimisé | Gain vs défaut | Gain vs historique | MAE CV défaut | MAE CV optimisé | Gain CV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression (OLS) | — | 0.010434 | 0.010434 | +0.00 % (non optimisé) | — | 0.013343 | 0.013343 | +0.00 % |
| Ridge | 0.010101 | 0.010429 | 0.009990 | +4.20 % | +1.09 % | 0.013285 | 0.012557 | +5.48 % |
| Lasso | — | 0.009989 | 0.009989 | **−0.003 %** | — | 0.012557 | 0.012551 | +0.05 % |
| Elastic Net | — | 0.009989 | 0.009989 | +0.00 % | — | 0.012557 | 0.012544 | +0.10 % |
| Decision Tree | — | 0.014629 | 0.010108 | +30.91 % | — | 0.016966 | 0.012617 | +25.63 % |
| Random Forest | 0.010005 | 0.010279 | 0.009933 | +3.37 % | +0.72 % | 0.013080 | 0.012546 | +4.08 % |
| Gradient Boosting | — | 0.010081 | 0.009990 | +0.91 % | — | 0.013316 | 0.012519 | +5.98 % |
| XGBoost | — | 0.010881 | 0.010007 | +8.04 % | — | 0.013933 | 0.012526 | +10.10 % |
| MLP | 0.009978 | 0.010037 | 0.010024 | +0.12 % | **−0.47 %** | 0.012638 | 0.012564 | +0.59 % |
| LSTM | — | 0.009988 | 0.009953 | +0.35 % | — | 0.012619 | 0.012534 | +0.68 % |
| GRU | — | 0.010008 | 0.009987 | +0.21 % | — | 0.012759 | 0.012527 | +1.82 % |

![MAE initiale vs optimisée](../../results/ml/comparison/figures/04_mae_initial_vs_optimized.png)

**Résultats signalés :**

- **Lasso** : l'optimisation dégrade très légèrement la MAE de Validation (−0.003 %). Le modèle
par défaut était déjà constant ; le modèle optimisé ne garde qu'une variable (`SPY_Lag_5`,
coefficient −5.2e-5).
- **MLP** : le MLP optimisé (0.010024) est **moins bon que le MLP historique** (0.009978),
soit −0.47 %. Le MLP historique avait été choisi sur la Validation et s'y arrêtait par early
stopping. Son avantage est donc en partie un biais de sélection, que le protocole actuel élimine.
- **OLS** n'a pas d'hyperparamètre : son gain est nul par construction.

## 10.2 Significativité : test de Diebold-Mariano contre Historical Mean

Le test porte sur les prévisions à un pas, avec la correction de Harvey-Leybourne-Newbold, sur
501 observations (`diebold_mariano_vs_historical_mean.csv`). Une statistique négative signifie
que le modèle a une perte plus faible que la moyenne historique (`mean(Target)` Train).

Valeurs après clarification de Historical Mean :

| Modèle (version) | DM (erreur absolue) | p-value | DM (erreur quadratique) | p-value |
|---|---:|---:|---:|---:|
| Random Forest (optimisé) | -1.489 | 0.137 | -0.923 | 0.356 |
| LSTM (optimisé) | -1.187 | 0.236 | -0.313 | 0.755 |
| GRU (optimisé) | -0.047 | 0.963 | +0.366 | 0.715 |
| Gradient Boosting (optimisé) | +0.037 | 0.970 | +0.827 | 0.409 |
| Lasso (optimisé) | +0.227 | 0.820 | +0.445 | 0.657 |
| XGBoost (optimisé) | +0.477 | 0.634 | +0.975 | 0.330 |
| Ridge (optimisé) | +0.525 | 0.600 | +0.725 | 0.469 |
| MLP (optimisé) | +0.630 | 0.529 | +1.330 | 0.184 |
| Decision Tree (optimisé) | +1.202 | 0.230 | +1.833 | 0.067 |
| Linear Regression (OLS) | +3.230 | **0.001** | +3.649 | **0.000** |
| Elastic Net (optimisé) | — | — | — | — |

Elastic Net est **identique** à Historical Mean : la différence de pertes est nulle (statistique
DM non définie / NaN). **Aucun modèle ne bat significativement** cette moyenne au seuil de 5 %
(Random Forest : p ≈ 0.14). OLS reste significativement moins bon.

## 10.3 Coût et complexité

Les temps sont mesurés sur CPU et varient d'une exécution à l'autre.

| Modèle | Entraînement défaut (s) | Entraînement optimisé (s) | Prédiction optimisé (ms, 501 dates) | Complexité défaut | Complexité optimisé | Unité |
|---|---:|---:|---:|---:|---:|---|
| Linear Regression (OLS) | 0.009 | 0.009 | 2.5 | 31 | 31 | coefficients non nuls + constante |
| Ridge | 0.010 | 0.006 | 1.6 | 31 | 31 | coefficients non nuls + constante |
| Lasso | 0.006 | 0.007 | 1.8 | 1 | 2 | coefficients non nuls + constante |
| Elastic Net | 0.006 | 0.006 | 1.6 | 1 | 1 | coefficients non nuls + constante |
| Decision Tree | 0.098 | 0.009 | 1.5 | 1 236 | 3 | feuilles |
| Random Forest | 0.978 | 0.297 | 72.4 | 78 130 | 925 | feuilles (total) |
| Gradient Boosting | 1.058 | 3.316 | 4.9 | 778 | 1 616 | feuilles (total) |
| XGBoost | 0.497 | 0.214 | 7.2 | 3 264 | 500 | feuilles (total) |
| MLP | 0.076 | 0.144 | 1.3 | 2 049 | 4 097 | paramètres entraînables |
| LSTM | 0.623 | 0.535 | 18.1 | 8 225 | 16 673 | paramètres entraînables |
| GRU | 0.743 | 4.030 | 27.5 | 6 177 | 12 513 | paramètres entraînables |

![Temps d'entraînement](../../results/ml/comparison/figures/05_training_time.png)

# 11. Analyse des hyperparamètres

![Historique Optuna](../../results/optimization/figures/optimization_history.png)
![Importance des hyperparamètres](../../results/optimization/figures/param_importances.png)

Les diagrammes en coordonnées parallèles sont dans
`results/optimization/figures/parallel_coordinates_<modèle>.png`, et les valeurs intermédiaires
avec le pruning dans `dl_intermediate_values.png`.

**Importance des hyperparamètres (fANOVA, essais COMPLETE).** Les paramètres de
**régularisation** dominent :

- `alpha` pèse 100 % pour Ridge et Lasso, 94 % pour Elastic Net ;
- `weight_decay` pèse 87 % pour le MLP ;
- `dropout` pèse 58 % pour LSTM et GRU, suivi du `learning_rate` ;
- pour les arbres, ce sont les contraintes de taille : `min_samples_split` (63 %) et `max_depth`
(19 %) pour l'arbre de décision, `max_features` (36 %) et `n_estimators` (28 %) pour le
Random Forest, `min_samples_leaf` (32 %) pour le Gradient Boosting, `n_estimators` (35 %) et
`max_depth` (22 %) pour XGBoost.

La longueur de séquence, la taille cachée et l'architecture du MLP pèsent presque rien.

**Les optima se situent vers les modèles les plus simples :**

- **Ridge** : alpha = 93 482, proche de la borne élargie de 100 000. Le plus grand coefficient
vaut 3.2e-5 : le modèle est quasiment la moyenne de Train (0.000137).
- **Elastic Net** : tous les coefficients sont annulés ; le modèle est **exactement constant**.
**Lasso** ne conserve que `SPY_Lag_5`.
- **Decision Tree** : profondeur 2, et seulement 3 feuilles une fois entraîné sur Train.
**XGBoost** : souches (`max_depth = 1`) avec un taux d'apprentissage de 0.0086.
**Gradient Boosting** : taux d'apprentissage de 0.0012. **Random Forest** : feuilles d'au moins
99 observations et 23 % des variables par séparation.
- **Réseaux** : le minimum de la perte d'early stopping est atteint dès les toutes premières
époques sur la plupart des folds, d'où un réentraînement final de 1, 2 et 8 époques.

Tout se passe comme si l'optimisation cherchait d'abord **jusqu'où rétrécir la prévision vers la
moyenne**. Les gains les plus forts (Decision Tree +30.9 %, XGBoost +8.0 %, Ridge +4.2 %,
Random Forest +3.4 %) viennent de modèles dont la configuration par défaut surapprenait.

# 12. Discussion des résultats

**L'optimisation améliore-t-elle les performances ?**

- **Oui, par rapport aux configurations par défaut** : la MAE de Validation s'améliore pour 8
modèles sur 10 optimisables (de +0.12 % à +30.9 %). Elastic Net est inchangé (constant avant
et après) et Lasso se dégrade de 0.003 %. La MAE CV s'améliore pour les 10. Ce gain est
essentiellement un **gain de régularisation** : il supprime le surapprentissage.
- **Non, par rapport à une prévision constante** : en validation croisée, la meilleure étude
(Gradient Boosting, 0.012519) ne fait que 0.3 % de mieux que la prévision constante (0.012557).
Sur la Validation, le meilleur modèle (Random Forest, 0.009933) fait 0.56 % de mieux que la
moyenne historique (0.009989), avec un R² de 0.0041 et une différence non significative
(DM p ≈ 0.14).
- **Par rapport aux résultats historiques (D05 v1)**, Ridge et Random Forest optimisés font mieux
que leur version historique (+1.09 % et +0.72 %) sans avoir vu la Validation. Le MLP optimisé
fait moins bien (−0.47 %) : l'avantage historique du MLP tenait en partie à sa sélection sur
la Validation.

**Limites d'entraînement MLP / LSTM / GRU (pipeline optimisé).** Les meilleures époques CV du
meilleur essai Optuna sont très faibles (médianes → 1, 2 et 8 époques de réentraînement final
sur Train). Ces réseaux sont donc des approximateurs **faiblement entraînés / fortement
régularisés**, proches d'une prévision moyenne, et non des modèles « profondément » calibrés.
Ils ne doivent pas être sur-interprétés avant D06.

**Pourquoi le meilleur modèle en MAE n'est pas nécessairement le meilleur pour le trading.**

- **La MAE récompense le rétrécissement.** Avec un rendement journalier dont l'écart-type
(environ 1.3 %) dépasse de loin toute espérance conditionnelle prévisible, la prévision qui
minimise l'erreur est presque constante. Elastic Net et Historical Mean sont **la même**
prévision constante ; Lasso en est extrêmement proche. Leur DA de 52.30 % n'est que la
**proportion de jours haussiers** (Buy-and-Hold déguisé).
- **`Position_Changes` ≠ turnover financier.** `Position_Changes` compte les bascules de
  signal Long/Cash. Ce n'est qu'un **proxy** : le coût réel dépend de la variation d'exposition
  et s'applique par côté (0,10 % nominal, 0,20 % en sensibilité) dans le backtest D06.
  - Gradient Boosting : meilleure DA (53.49 %), 170 bascules de signal.
  - Random Forest : 1er en MAE, **197** bascules ; un ordre de grandeur 197 × 0,10 % ≈ 19,7 %
    illustre le risque de frais, **sans** constituer un PnL net.
  - LSTM : 16 bascules, Long 96 % du temps ≈ Buy-and-Hold.
- **Une DA de 53 % sur 501 séances n'est pas distinguable du hasard ou du « toujours Long »** :
l'erreur-type d'une proportion de ce type est d'environ ±2.2 points.

Le choix d'un modèle pour D06 devra donc se faire sur des critères de stratégie (rendement net
de coûts, drawdown, turnover réel), pas sur la seule MAE.

**Première lecture par régime de volatilité (Validation).** Une séance est classée « forte
volatilité » si `IWM_Vol_20` (connue à la clôture t) dépasse la médiane de Train (0.013513).
On obtient 178 séances de forte volatilité et 323 de faible volatilité.

| Modèle | MAE faible vol. | MAE forte vol. | DA faible vol. | DA forte vol. |
|---|---:|---:|---:|---:|
| Random Forest | 0.009710 | 0.010337 | 50.46 % | 57.87 % |
| LSTM | 0.009732 | 0.010353 | 52.01 % | 55.06 % |
| Gradient Boosting | 0.009758 | 0.010411 | 54.49 % | 51.69 % |
| GRU | 0.009747 | 0.010423 | 48.92 % | 51.12 % |
| Historical Mean (baseline) | 0.009743 | 0.010436 | 50.15 % | 56.18 % |
| Elastic Net | 0.009743 | 0.010436 | 50.15 % | 56.18 % |
| Lasso | 0.009743 | 0.010437 | 50.15 % | 56.18 % |
| Ridge | 0.009744 | 0.010437 | 50.77 % | 52.81 % |
| XGBoost | 0.009756 | 0.010461 | 54.80 % | 48.88 % |
| MLP | 0.009745 | 0.010531 | 52.63 % | 47.75 % |
| Decision Tree | 0.009824 | 0.010622 | 50.15 % | 57.87 % |
| Linear Regression (OLS) | 0.010231 | 0.010802 | 46.75 % | 49.44 % |

- La MAE augmente pour tous les modèles en forte volatilité : l'erreur suit l'amplitude des
rendements.
- Le classement est assez stable : Random Forest et LSTM sont devant la moyenne historique dans
les deux régimes.
- En faible volatilité, Gradient Boosting et XGBoost dépassent le « toujours Long » de 4.3 à 4.7
points de DA, mais perdent leur avantage en forte volatilité.
- Avec 178 et 323 observations, ces écarts restent dans la marge d'incertitude d'environ ±3.7 et
±2.8 points. Ils ne permettent pas encore de répondre à la question scientifique, qui devra
être tranchée sur le Test et en backtest.

# 13. Limites et risques de surapprentissage

1. **Sélection sur la Validation.** Comparer 11 modèles sur la même Validation, puis retenir le

   meilleur, réintroduit un biais de sélection (comparaisons multiples). La MAE de Validation du
    modèle choisi est optimiste. Seul le Test, utilisé une seule fois, donnera une estimation non biaisée.
2. **Signal très faible.** Les écarts entre modèles (moins de 0.6 % de MAE) sont du même ordre

   que la variabilité entre folds et ne sont pas significatifs (§10.2). Le classement peut
    s'inverser sur une autre période.
3. **Budget de recherche.** 30 essais, dont 10 aléatoires, explorent mal des espaces de 5 à 7

   dimensions (XGBoost, Random Forest). Les surfaces de réponse sont toutefois très plates près de
    la prévision constante, ce qui limite l'enjeu. Pour le deep learning, 50 essais sur 90 ont été
    prunés : 33 après 2 folds, 10 après 3 et 7 après 4.
4. **Surapprentissage de l'objectif CV.** Avec 5 folds de 206 séances et un objectif bruité, le

   meilleur essai est partiellement sélectionné sur le bruit de la CV : l'écart entre MAE CV et
    MAE de Validation n'est pas constant d'un modèle à l'autre.
5. **Réseaux.**
   - Le réentraînement final utilise la médiane des meilleures époques (1 à 8) : ce sont des
    modèles très peu entraînés, proches de leur initialisation et de la moyenne de la cible.
   - Une seule graine (42) a été utilisée ; la variance due à l'initialisation n'est pas mesurée.
   - La perte d'entraînement (MSE) diffère de l'objectif (MAE).
6. **Pruning.** Une étude MLP partielle (16 essais, pruner standard inopérant) a été supprimée

   et relancée avec `FoldMedianPruner` (§6). La valeur enregistrée pour un essai PRUNED est une
    MAE partielle (2 folds) : elle est exclue de la colonne `Objective_CV_MAE` de `all_trials.csv`.
7. **Reprise d'étude.** En cas d'interruption, le sampler TPE est réinitialisé : la suite est

   reproductible mais pas identique à une exécution sans interruption.
8. **Convention de DA** héritée de D05 v1 : un rendement réel nul compte comme une erreur.
9. **Ridge** atteint presque la borne élargie (1e5) : l'optimum réel est une prévision constante.
10. **Historical Mean** a été clarifiée post-audit (`mean(Target)` Train). L'ancienne définition
    est archivée ; les 11 modèles gelés n'ont pas été retouchés.

# 14. Conclusion scientifique

- Le benchmark couvre 11 modèles. Les 10 modèles optimisables ont fait l'objet de 300 essais
Optuna (250 COMPLETE, 50 PRUNED, 0 FAIL), selon un protocole qui n'utilise que Train pour
l'optimisation et la normalisation, et des séquences LSTM/GRU sans fuite aux frontières.
- **L'optimisation améliore nettement les modèles par rapport à leurs réglages par défaut**
(jusqu'à +30.9 % de MAE de Validation pour l'arbre de décision). Ce gain vient surtout d'une
**régularisation plus forte**, qui ramène les prévisions vers la moyenne.
- **Aucun modèle ne bat significativement la moyenne historique** sur la Validation 2023–2024.
Le Random Forest optimisé est premier en MAE (0.009933) et en RMSE (0.012802), avec un R² de
0.0041, devant le LSTM. Leur avantage reste statistiquement non significatif (DM p ≈ 0.14 et 0.24).
- La version historique du MLP, que la v1 présentait comme meilleure, est dépassée en MAE par le
Random Forest et le LSTM optimisés. Sa propre version optimisée, sans accès à la Validation,
fait moins bien. Cela confirme le caractère **optimiste** d'une sélection sur la Validation.
- Pour le trading, la MAE ne suffit pas. Les modèles de MAE minimale sont soit constants (DA égale
à la proportion de jours haussiers), soit à fort turnover. D06 devra les comparer **nets de
coûts**, avec la moyenne historique et le Buy-and-Hold comme références.
- Les modèles sont **gelés** (`models/optimized/`). Le Test 2025–2026 n'a jamais été chargé : il
pourra servir, une seule fois, à vérifier si l'absence d'avantage prédictif se confirme hors
échantillon et, en particulier, pendant les épisodes de forte volatilité des petites capitalisations.

---

# Annexe A — Fichiers et reproduction

**Code :**

| Fichier | Rôle |
|---|---|
| `src/ml_common.py` | chargement protégé (Test interdit par défaut), métriques, test de Diebold-Mariano, graines, versions |
| `src/models/registry.py` | registre des 11 modèles |
| `src/models/*_model.py`, `decision_tree.py`, `elastic_net.py`, `gradient_boosting.py`, `linear_regression.py` | spécifications des modèles (Ridge, RF, MLP : `main()` **LEGACY** bloqué sans opt-in ; `build_model()` pour le pipeline) |
| `src/models/baselines.py` | baselines ; Historical Mean = `mean(Target)` Train ; legacy Current archivé |
| `src/models/torch_models.py` | MLP, LSTM et GRU : entraînement, early stopping, checkpoint, sauvegarde |
| `src/models/sequence_utils.py` | panel de features et fenêtres temporelles |
| `src/optimization/config.py` | protocole et espaces de recherche |
| `src/optimization/cross_validation.py` | validation croisée temporelle avec scaler par fold |
| `src/optimization/objectives.py` | fonction objectif Optuna commune |
| `src/optimization/study_manager.py` | SQLite, reprise, plafond de 30 essais, `FoldMedianPruner`, exports |
| `src/optimization/run_optimization.py` | lancement des études |
| `src/optimization/plots.py` | figures Optuna |
| `src/benchmark_d05.py` | benchmark, comparaisons, figures, gel des modèles |
| `src/refresh_historical_mean_comparison.py` | mise à jour chirurgicale des tables/figures liées à Historical Mean |
| `tests/test_d05_*.py` | 58 tests pytest |

**Résultats :**

- `results/optimization/` : `optuna_studies.db`, `best_params.csv`, `all_trials.csv`,
`optimization_summary.csv`, `param_importances.csv`, `figures/` et journaux d'exécution.
- `results/ml/baseline/` : résultats historiques recalculés, modèles par défaut, folds de CV et
prévisions datées.
- `results/ml/baselines/` : baselines Validation ; archive
  `archive_mean_current_return/` (ancienne HM) ; `historical_mean_definition.json`.
- `results/ml/optimized/` : benchmark optimisé et prévisions datées (**non modifiés** après gel).
- `results/ml/comparison/` : `ranking_validation.csv`, `initial_vs_optimized.csv`,
`diebold_mariano_vs_historical_mean.csv`, `regime_analysis_validation.csv`,
`validation_predictions_aligned.csv`, `historical_mean_refresh_note.json` et `figures/`.
- `models/initial/` contient les copies des modèles historiques et `defaults/` ;
`models/optimized/` contient les 11 modèles gelés et `frozen_models_manifest.json`.

Le dossier `results/ml/baseline/` (benchmark initial) est distinct de `results/ml/baselines/`
(baselines naïves historiques, non modifiées).

**Reproduction (depuis la racine du dépôt) :**

```bash
pip install -r requirements.txt
python -m src.optimization.run_optimization      # 300 essais (reprend l'étude si elle existe)
python -m src.optimization.run_optimization --export-only   # exports + figures uniquement
python -m src.benchmark_d05                      # fit Train -> Validation, comparaison, gel
python -m pytest tests -q
```

Environnement d'exécution : Python 3.11.9, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
torch 2.15.0 (CPU), xgboost 3.2.0, optuna 5.1.0. Ces versions sont enregistrées dans le manifeste
des modèles gelés.

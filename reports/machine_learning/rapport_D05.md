# Rapport D05 — Comparaison et optimisation de 11 modèles de prévision

**Projet :** QUANT LAB — Variante B02 (ETF IWM)  
**Étape :** D05 — Machine Learning & Deep Learning  
**Périmètre d'évaluation :** Validation 2023–2024 uniquement  
**Jeu Test 2025–2026 :** non chargé, non utilisé (réservé à l'évaluation finale)  
**Statut des artefacts :** modèles gelés dans `models/optimized/` (6 décembre 2026)

---

## 1. Introduction et problématique

La prévision des rendements journaliers d'un ETF de petites capitalisations américaines
(IWM) est un problème difficile : le rapport signal/bruit est faible, les relations
entre variables sont instables dans le temps, et une erreur de spécification se
traduit rapidement par des coûts de transaction élevés.

D05 répond à une question simple mais exigeante : **parmi un éventail large de
modèles (linéaires, arbres, réseaux de neurones), existe-t-il un gain prédictif
mesurable et statistiquement significatif par rapport à une référence naïve**,
lorsque l'optimisation et la sélection sont strictement confinées au Train ?

Ce rapport présente les résultats réellement obtenus dans le dépôt, après audit
méthodologique et clarifications post-audit. Aucune expérimentation n'a été
relancée pour sa rédaction.

---

## 2. Objectifs de D05

1. Comparer **11 modèles** appartenant à trois familles (linéaire, Machine Learning,
   Deep Learning), plus des baselines naïves.
2. Optimiser **10** d'entre eux avec Optuna (OLS n'a pas d'hyperparamètre libre).
3. Garantir l'absence de fuite : Validation et Test n'entrent jamais dans l'objectif
   Optuna ni dans le scaling.
4. Produire un classement Validation reproductible, un test de Diebold-Mariano et
   une analyse par régime de volatilité.
5. Geler les modèles retenus pour D06 (backtest et coûts de transaction).

**Distinction importante.** Les résultats « historiques » (D05 v1 : Ridge, Random
Forest, MLP sélectionnés sur Validation) et les résultats du **pipeline optimisé**
(Train uniquement) ne doivent pas être confondus. Le présent rapport privilégie
les modèles **optimisés gelés**, et cite les historiques uniquement comme
référence documentaire.

---

## 3. Présentation des données

### Tableau 1 — Présentation du jeu de données

| Élément | Description | Valeur |
|---|---|---|
| Actif étudié | ETF small-cap américain | IWM |
| Benchmark | ETF large-cap américain | SPY |
| Fréquence | Rendements et features journaliers | Quotidienne (séances boursières) |
| Période globale documentée | Train + Validation + Test (Test hors périmètre D05) | 2018-02-01 → 2026-10-30 (cibles) |
| Variables explicatives | Features causales brutes (non scalées globalement) | **30** |
| Observations Train | Dates de décision | **1 237** (2018-02-01 → 2022-12-29) |
| Observations Validation | Dates de décision | **501** (2023-01-03 → 2024-12-30) |
| Observations Test | Documentées, **non chargées** dans D05 | **458** (2025-01-02 → 2026-10-29) |

Sources : `models/optimized/frozen_models_manifest.json`, découpage documenté dans
`data/processed/ml_splits/`, chargement protégé via `src/ml_common.py`.

**Interprétation.** Le Train couvre plusieurs régimes de marché (2018–2022), ce qui
rend la validation croisée temporelle pertinente. La Validation 2023–2024 sert
uniquement d'évaluation hors optimisation. Le Test reste scellé pour l'évaluation
finale.

---

## 4. Construction des variables et de la cible

- **Cible (`Target`)** : rendement de IWM à la séance suivante
  \(R_{t+1} = P_{t+1}/P_t - 1\).
- **Features (30)** : rendements courants IWM/SPY, lags (1, 2, 3, 5, 10), moyennes
  mobiles, volatilités et momentum sur fenêtres 5 / 10 / 20 pour IWM et SPY.
- Toutes les features sont **causales** : elles sont connues à la clôture de la
  date de décision \(t\).
- Le scaling n'est **jamais** global : chaque modèle ajuste son `StandardScaler`
  (ou équivalent interne pour les réseaux) uniquement sur les observations
  d'entraînement qui lui sont fournies.

---

## 5. Découpage Train / Validation / Test

| Split | Dates de décision | Dates cibles | n | Usage dans D05 |
|---|---|---|---|---|
| Train | 2018-02-01 → 2022-12-29 | 2018-02-02 → 2022-12-30 | 1 237 | Entraînement, CV Optuna, scaling |
| Validation | 2023-01-03 → 2024-12-30 | 2023-01-04 → 2024-12-31 | 501 | Évaluation comparative uniquement |
| Test | 2025-01-02 → 2026-10-29 | 2025-01-03 → 2026-10-30 | 458 | **Interdit** (protégé dans le code) |

**Interprétation.** Ce découpage chronologique évite le mélange temporel. Les
scripts historiques Ridge / Random Forest / MLP (D05 v1) qui sélectionnaient sur
Validation sont marqués **LEGACY** et bloqués sans opt-in explicite.

---

## 6. Présentation des trois familles de modèles

| Famille | Modèles | Idée centrale |
|---|---|---|
| Linéaire | OLS, Ridge, Lasso, Elastic Net | Relations linéaires ; Ridge/Lasso/EN régularisent vers la moyenne |
| Machine Learning | Decision Tree, Random Forest, Gradient Boosting, XGBoost | Non-linéarités et interactions par partitions / boosting |
| Deep Learning | MLP, LSTM, GRU | MLP tabulaire ; LSTM/GRU sur fenêtres temporelles de features |

**Baseline de référence post-audit.** Historical Mean prédit la constante
`mean(Target)` calculée **exclusivement sur Train**
(= 0,00013666…). L'ancienne définition `mean(IWM_Return_Current)` est archivée
(`results/ml/baselines/archive_mean_current_return/`).

---

## 7. Architecture des modèles Deep Learning

Les architectures ci-dessous sont celles réellement utilisées pour les modèles
**optimisés gelés** (`models/optimized/*.pt`, `src/models/torch_models.py`,
`src/models/mlp_model.py`).

### Tableau 5 — Architecture des modèles Deep Learning (pipeline optimisé)

| Élément | MLP | LSTM | GRU |
|---|---|---|---|
| Type d'entrée | Vecteur 30 features (date \(t\)) | Fenêtre \(L \times 30\) | Fenêtre \(L \times 30\) |
| Longueur de séquence | — | **20** | **30** |
| Couches cachées / récurrentes | **2** couches denses : **64** puis **32** neurones | **2** couches LSTM, `hidden_size=32` | **2** couches GRU, `hidden_size=32` |
| Activation | **ReLU** (entre couches denses) | État récurrent + tête linéaire | État récurrent + tête linéaire |
| Dropout | Non (régularisation via `weight_decay`) | **0,0715** (entre couches RNN + avant tête) | **0,3942** |
| Tête de sortie | Linéaire → 1 | Linéaire(`hidden_size` → 1) | Linéaire(`hidden_size` → 1) |
| Fonction de perte | **MSE** | **MSE** | **MSE** |
| Optimiseur | **Adam** | **Adam** | **Adam** |
| Learning rate | 0,002074 | 0,000366 | 0,000314 |
| Weight decay | 0,002897 | 0 (fixe) | 0 (fixe) |
| Batch size | 32 | 64 | 128 |
| Époques finales (réentraînement Train) | **1** (médiane des best epochs CV) | **2** | **8** |
| Paramètres entraînables | 4 097 | 16 673 | 12 513 |
| Early stopping (en CV uniquement) | Sur les 15 % chronologiques du fold train | idem | idem |

Sources : `results/optimization/best_params.csv`,
`models/optimized/frozen_models_manifest.json`,
`results/ml/comparison/ranking_validation.csv` (complexité),
`src/models/torch_models.py`.

**Interprétation.** Les réseaux optimisés sont peu entraînés en réentraînement
final (1 à 8 époques). Cela les rapproche d'une prévision quasi constante et
limite le risque de surapprentissage, mais restreint aussi leur capacité à
exploiter des dynamiques complexes.

---

## 8. Méthodologie d'entraînement

1. **Optimisation sur Train uniquement** via `TimeSeriesSplit(n_splits=5)`.
2. **Scaler par fold** (ou scaler interne torch) ajusté seulement sur la partie
   train du fold.
3. **Objectif** : moyenne des MAE des 5 folds.
4. **Réseaux** : early stopping sur les 15 % les plus récents du fold train ;
   réentraînement final sur tout Train pendant la **médiane** des meilleures
   époques des folds.
5. **Évaluation** sur les 501 dates de Validation, alignées pour tous les modèles
   (y compris LSTM/GRU grâce au panel de features).
6. **Gel** des poids, hyperparamètres, graines et versions de bibliothèques.

Les scripts `main()` historiques de Ridge, Random Forest et MLP restent dans le
dépôt mais sont bloqués (`ALLOW_LEGACY_D05=1` requis) afin d'éviter une
re-sélection accidentelle sur Validation avant D06.

---

## 9. Optimisation des hyperparamètres avec Optuna et TPE

### Tableau 3 — Protocole Optuna

| Élément | Valeur constatée |
|---|---|
| Modèles optimisés | **10** (OLS exclu) |
| Essais par modèle | **30** |
| Essais totaux | **300** |
| COMPLETE | **250** |
| PRUNED | **50** |
| FAIL | **0** |
| Sampler | `TPESampler(seed=42, n_startup_trials=10)` |
| Graine | **42** |
| Plis temporels | **5** (`TimeSeriesSplit`) |
| Métrique objectif | **MAE** moyenne des folds (minimisation) |
| Pruning (linéaire / arbres) | `NopPruner` |
| Pruning (MLP / LSTM / GRU) | `FoldMedianPruner` (médiane de la MAE CV courante) |
| Stockage | `results/optimization/optuna_studies.db` |

Sources : `results/optimization/optimization_summary.csv`,
`results/optimization/all_trials.csv`, `src/optimization/config.py`.

### Tableau 4 — Meilleurs hyperparamètres (10 modèles optimisés)

| Modèle | Hyperparamètre | Valeur optimale | Source |
|---|---|---|---|
| Ridge | alpha | 93481,80720706693 | `best_params.csv` / trial 23 |
| Lasso | alpha | 0,0024437904324257527 | trial 17 |
| Elastic Net | alpha | 0,003897195676626485 | trial 15 |
| Elastic Net | l1_ratio | 0,7535036687011205 | trial 15 |
| Decision Tree | max_depth | 2 | trial 11 |
| Decision Tree | min_samples_split | 88 | trial 11 |
| Decision Tree | min_samples_leaf | 60 | trial 11 |
| Decision Tree | max_features | 0,7954539672640063 | trial 11 |
| Random Forest | n_estimators | 150 | trial 25 |
| Random Forest | max_depth | 6 | trial 25 |
| Random Forest | min_samples_split | 55 | trial 25 |
| Random Forest | min_samples_leaf | 99 | trial 25 |
| Random Forest | max_features | 0,22861730189817397 | trial 25 |
| Gradient Boosting | n_estimators | 400 | trial 22 |
| Gradient Boosting | learning_rate | 0,0011623957760545432 | trial 22 |
| Gradient Boosting | max_depth | 3 | trial 22 |
| Gradient Boosting | min_samples_leaf | 39 | trial 22 |
| Gradient Boosting | subsample | 0,8012820608466856 | trial 22 |
| XGBoost | n_estimators | 250 | trial 18 |
| XGBoost | learning_rate | 0,008621487499837821 | trial 18 |
| XGBoost | max_depth | 1 | trial 18 |
| XGBoost | min_child_weight | 1,8937557854037637 | trial 18 |
| XGBoost | subsample | 0,7532379680929838 | trial 18 |
| XGBoost | colsample_bytree | 0,6696680239343236 | trial 18 |
| XGBoost | reg_lambda | 14,645448648330712 | trial 18 |
| MLP | hidden_layers | 64-32 | trial 29 |
| MLP | learning_rate | 0,002074493452423595 | trial 29 |
| MLP | weight_decay | 0,0028971386442394054 | trial 29 |
| MLP | batch_size | 32 | trial 29 |
| LSTM | sequence_length | 20 | trial 10 |
| LSTM | hidden_size | 32 | trial 10 |
| LSTM | num_layers | 2 | trial 10 |
| LSTM | dropout | 0,07145505237637535 | trial 10 |
| LSTM | learning_rate | 0,0003656454791942192 | trial 10 |
| LSTM | batch_size | 64 | trial 10 |
| GRU | sequence_length | 30 | trial 11 |
| GRU | hidden_size | 32 | trial 11 |
| GRU | num_layers | 2 | trial 11 |
| GRU | dropout | 0,39424950953998983 | trial 11 |
| GRU | learning_rate | 0,0003138494625030811 | trial 11 |
| GRU | batch_size | 128 | trial 11 |

**Interprétation.** Optuna pousse systématiquement vers une **forte régularisation**
(Ridge α ≈ 9,3×10⁴, arbres peu profonds, learning rates faibles, réseaux peu
entraînés). L'optimum de prévision sous MAE se rapproche donc d'une prévision
proche de la moyenne.

![Évolution Optuna](figures/03_optuna_best_mae_evolution.png)

*Graphique 3 — Évolution de la meilleure MAE CV (Train) au fil des 30 essais,
par modèle. Source : `results/optimization/all_trials.csv`.*

---

## 10. Métriques d'évaluation

| Métrique | Définition opérationnelle |
|---|---|
| MAE | Erreur absolue moyenne sur les rendements |
| RMSE | Racine de l'erreur quadratique moyenne |
| DA | Directional Accuracy : concordance des signes (convention D05 v1) |
| R² | Coefficient de détermination |
| Position_Changes | Nombre de bascules du signal Long (`ŷ > 0`) ↔ Cash |
| DM | Test de Diebold-Mariano vs Historical Mean (erreurs absolues / carrées) |

**Attention.** `Position_Changes` n'est **pas** le turnover financier (pas de
notion de volume, de coûts, ni de PnL). C'est un proxy de fréquence de
rebalancement du signal binaire.

---

## 11. Résultats comparatifs des 11 modèles

### Tableau 2 — Comparaison Validation (modèles optimisés + baselines)

Période : Validation 2023–2024, **501** observations alignées.  
Source : `results/ml/comparison/ranking_validation.csv`.

| Famille | Modèle | MAE | RMSE | DA (%) | R² | Position_Changes |
|---|---|---:|---:|---:|---:|---:|
| Machine Learning | Random Forest | 0,009933 | 0,012802 | 53,09 | 0,0041 | 197 |
| Deep Learning | LSTM | 0,009953 | 0,012825 | 53,09 | 0,0006 | 16 |
| Deep Learning | GRU | 0,009987 | 0,012849 | 49,70 | −0,0032 | 58 |
| Linear | Elastic Net | 0,009989 | 0,012835 | 52,30 | −0,0010 | 0 |
| Baseline | Historical Mean | 0,009989 | 0,012835 | 52,30 | −0,0010 | 0 |
| Linear | Lasso | 0,009989 | 0,012835 | 52,30 | −0,0011 | 0 |
| Machine Learning | Gradient Boosting | 0,009990 | 0,012859 | 53,49 | −0,0047 | 170 |
| Linear | Ridge | 0,009990 | 0,012837 | 51,50 | −0,0013 | 20 |
| Baseline | Zero Return | 0,009995 | 0,012840 | —* | −0,0018 | 0 |
| Machine Learning | XGBoost | 0,010007 | 0,012871 | 52,69 | −0,0067 | 147 |
| Deep Learning | MLP | 0,010024 | 0,012910 | 50,90 | −0,0127 | 88 |
| Machine Learning | Decision Tree | 0,010108 | 0,013045 | 52,89 | −0,0341 | 8 |
| Linear | OLS | 0,010434 | 0,013395 | 47,70 | −0,0902 | 210 |

\* La DA de Zero Return est absente de `ranking_validation.csv` (prévision nulle :
pas de direction au sens de la convention). Dans
`baselines_comparison.csv`, la colonne DA vaut 0,0 par convention locale du
script baselines — **ne pas confondre** avec une DA mesurée sur un signal signé.

**Note.** Ce tableau concerne les modèles **optimisés** (et baselines). Les scores
historiques D05 v1 (sélection Validation) sont volontairement exclus ici pour
éviter toute confusion.

![MAE](figures/01_mae_comparison_validation.png)

*Graphique 1 — MAE Validation, triée de la meilleure à la moins bonne. Le Random
Forest optimisé est mis en évidence.*

![DA](figures/02_directional_accuracy_validation.png)

*Graphique 2 — Directional Accuracy Validation, avec référence à 50 %.*

**Interprétation.**
- L'écart de MAE entre le 1er (Random Forest) et Historical Mean est de l'ordre
  de **5,6×10⁻⁵** seulement.
- Elastic Net optimisé est **identique** à Historical Mean (prévision constante =
  moyenne de Target sur Train).
- La DA maximale (Gradient Boosting, 53,49 %) reste proche de la proportion de
  jours haussiers / d'une règle naïve « toujours Long ».
- Le R² est quasi nul, voire négatif : aucun modèle n'explique une fraction
  économiquement nette de la variance des rendements journaliers.

Référence supplémentaire utile (baselines naïves, même Validation) :

| Baseline | MAE | RMSE | DA (%) |
|---|---:|---:|---:|
| Historical Mean (canonique) | 0,009989 | 0,012835 | 52,30 |
| Historical Mean legacy (Current) | 0,009989 | 0,012835 | 52,30 |
| Zero Return | 0,009995 | 0,012840 | 0,0* |
| Rolling Mean 20 | 0,010272 | 0,013166 | 48,70 |
| Rolling Mean 5 | 0,011306 | 0,014250 | 46,11 |
| Last Return | 0,013923 | 0,017755 | 48,30 |

Source : `results/ml/baselines/baselines_comparison.csv`.

---

## 12. Comparaison statistique avec Diebold-Mariano

### Tableau 6 — Diebold-Mariano vs Historical Mean (erreurs absolues)

Période : Validation, n = 501.  
Source : `results/ml/comparison/diebold_mariano_vs_historical_mean.csv`.  
Convention : une statistique **négative** signifie une perte moyenne inférieure
à celle de Historical Mean (meilleure MAE).

| Paire | DM | p-value | Interprétation | Significatif (5 %) ? |
|---|---:|---:|---|---|
| Random Forest optimisé vs HM | −1,489 | 0,137 | RF légèrement meilleur en MAE | **Non** |
| LSTM optimisé vs HM | −1,187 | 0,236 | LSTM légèrement meilleur | **Non** |
| GRU optimisé vs HM | −0,047 | 0,963 | Quasi égalité | **Non** |
| Elastic Net optimisé vs HM | — | — | Différence de pertes **nulle** (modèles identiques) | Non applicable |
| Gradient Boosting vs HM | 0,037 | 0,970 | Quasi égalité | **Non** |
| Ridge optimisé vs HM | 0,525 | 0,600 | Légèrement moins bon | **Non** |
| MLP optimisé vs HM | 0,630 | 0,529 | Légèrement moins bon | **Non** |
| OLS vs HM | 3,230 | 0,001 | OLS significativement **pire** | **Oui (contre OLS)** |

**Interprétation.** Aucun modèle optimisé ne bat Historical Mean de façon
statistiquement significative au seuil de 5 % sur la Validation. Le Random Forest,
meilleur en MAE ponctuelle, reste compatible avec l'hypothèse d'égalité des
pertes (p ≈ 0,14). OLS est le seul cas clairement inférieur à la baseline.

---

## 13. Analyse des régimes de volatilité

### Tableau 7 — Régimes de volatilité (Validation)

| Élément | Valeur |
|---|---|
| Variable de régime | `IWM_Vol_20` |
| Seuil | **0,013513** |
| Méthode | **Médiane de `IWM_Vol_20` sur Train uniquement** |
| Observations faible volatilité | **323** |
| Observations forte volatilité | **178** |
| Ajustement du seuil sur Validation/Test | **Non** |

MAE par modèle et par régime (extrait des modèles les plus pertinents) :

| Modèle | MAE faible vol. | MAE forte vol. | DA faible vol. (%) | DA forte vol. (%) |
|---|---:|---:|---:|---:|
| Random Forest | 0,009710 | 0,010337 | 50,46 | 57,87 |
| LSTM | 0,009732 | 0,010353 | 52,01 | 55,06 |
| Historical Mean / Elastic Net | 0,009743 | 0,010436 | 50,15 | 56,18 |
| Lasso | 0,009743 | 0,010437 | 50,15 | 56,18 |
| GRU | 0,009747 | 0,010423 | 48,92 | 51,12 |
| Gradient Boosting | 0,009758 | 0,010411 | 54,49 | 51,69 |
| OLS | 0,010231 | 0,010802 | 46,75 | 49,44 |

Source complète : `results/ml/comparison/regime_analysis_validation.csv`.

![Régimes](figures/04_regime_mae_validation.png)

*Graphique 4 — MAE Validation en faible vs forte volatilité.*

**Interprétation.** Tous les modèles sont moins précis en forte volatilité (MAE
plus élevée), ce qui est attendu. Random Forest et LSTM restent légèrement
devant Historical Mean dans les deux régimes, mais les écarts sont petits au
regard de la taille des sous-échantillons (178 / 323). La DA en forte volatilité
peut sembler plus élevée pour certains modèles, sans prouver un avantage
exploitable hors coûts.

---

## 14. Analyse des changements de signal

![MAE vs Position_Changes](figures/05_mae_vs_position_changes.png)

*Graphique 5 — Compromis entre MAE et `Position_Changes`.  
Rappel : `Position_Changes` ≠ turnover financier et ≠ rentabilité.*

| Profil | Exemples | Lecture |
|---|---|---|
| Quasi constants | Elastic Net, Lasso, Historical Mean (`Position_Changes = 0`) | MAE compétitive, aucun rebalancement de signal |
| Peu de changements | Decision Tree (8), LSTM (16), Ridge (20) | Signal rare ; LSTM combine bonne MAE et faible activité |
| Très actifs | Random Forest (197), OLS (210), Gradient Boosting (170) | Meilleure MAE possible, mais coût de transaction potentiellement élevé |

**Interprétation pour D06.** Une MAE minimale ne suffit pas. Un modèle comme le
Random Forest devra être jugé **net de coûts**. LSTM offre un profil plus
économe en changements de signal pour une MAE voisine.

---

## 15. Audit méthodologique et sécurisation

Un audit scientifique a conclu à une validation de D05 **sous réserves**, puis
des clarifications limitées ont été appliquées :

1. **Historical Mean** recentrée sur `mean(Target)` Train ; ancienne définition
   archivée.
2. Scripts Ridge / RF / MLP historiques marqués **LEGACY** et bloqués par défaut.
3. Rapport mis à jour pour séparer historiques / optimisés, limites DL, et
   distinction `Position_Changes` / turnover.
4. Préservation stricte : pas de relance Optuna, pas de modification des 11
   prévisions optimisées, pas de chargement du Test.

Contrôle de préservation (mission documentaire) : les SHA-256 de
`models/optimized/` correspondent toujours à
`results/ml/comparison/historical_mean_refresh_note.json`.

---

## 16. Limites de l'étude

1. **Horizon et bruit.** Un rendement journalier IWM est très bruité ; 501 points
   de Validation ne permettent pas de détecter de petits avantages.
2. **Régularisation dominante.** L'optimum Optuna ramène souvent près de la
   moyenne ; le gain prédictif réel est mince.
3. **Réseaux peu entraînés.** Médianes d'époques finales = 1 / 2 / 8 (MLP / LSTM /
   GRU) : modèles proches de l'initialisation / de la moyenne.
4. **Une seule graine (42)** pour les réseaux : variance d'initialisation non
   mesurée.
5. **Budget Optuna.** 30 essais (dont 10 aléatoires) explorent imparfaitement des
   espaces à 5–7 dimensions.
6. **DA conventionnelle.** Un rendement réel nul compte comme erreur directionnelle.
7. **`Position_Changes`** n'est qu'un proxy ; le coût réel dépendra du backtest D06.
8. **Pas d'évaluation Test** dans ce rapport (volontaire).

---

## 17. Conclusion et transition vers D06

### Tableau 8 — Synthèse des résultats D05

| Question | Réponse fondée sur les artefacts |
|---|---|
| Meilleur modèle en MAE (Validation) | **Random Forest optimisé** (0,009933) |
| Meilleur modèle en DA (Validation) | **Gradient Boosting optimisé** (53,49 %) |
| Meilleure référence naïve | **Historical Mean** (`mean(Target)` Train), MAE 0,009989 |
| Test DM vs Historical Mean | **Aucun** modèle optimisé significativement meilleur à 5 % ; RF p ≈ 0,14 ; LSTM p ≈ 0,24 |
| Limite principale | Écarts de MAE très faibles ; forte régularisation ; DL peu entraîné |
| Conclusion D05 | L'optimisation améliore les réglages par défaut, mais **ne démontre pas** un avantage prédictif robuste face à la moyenne historique sur 2023–2024 |

D05 a donc produit un banc d'essai propre, audité et gelé. La suite logique
(**D06**) consistera à évaluer les modèles retenus dans un cadre de trading :
coûts de transaction, drawdown, comparaison nette à Historical Mean et au
Buy-and-Hold, **sans rouvrir l'optimisation** et en n'ouvrant le Test qu'une
seule fois pour la vérification finale.

---

## Annexe A — Inventaire des fichiers consultés

| Fichier | Nature | Statut | Période |
|---|---|---|---|
| `results/ml/comparison/ranking_validation.csv` | Classement MAE/RMSE/DA/R²/`Position_Changes` | Optimisé + baselines | Validation |
| `results/ml/comparison/diebold_mariano_vs_historical_mean.csv` | Tests DM | Optimisé (+ historiques documentaires) | Validation |
| `results/ml/comparison/regime_analysis_validation.csv` | MAE/DA par régime | Optimisé + HM | Validation |
| `results/ml/comparison/initial_vs_optimized.csv` | Gains défaut → optimisé | Optimisé / défaut / historique | Validation + CV Train |
| `results/ml/comparison/validation_predictions_aligned.csv` | Prévisions alignées | Optimisé / défaut / historique | Validation |
| `results/ml/optimized/optimized_benchmark_validation.csv` | Benchmark optimisé | Optimisé | Validation |
| `results/ml/optimized/predictions/*_optimized_*.csv` | Prévisions datées | Optimisé | Validation |
| `results/ml/baselines/baselines_comparison.csv` | Baselines naïves | Baseline (HM clarifiée) | Validation |
| `results/ml/baselines/historical_mean_definition.json` | Définition HM | Post-audit | Train |
| `results/ml/baselines/archive_mean_current_return/*` | Ancienne HM | Historique archivé | Validation |
| `results/optimization/best_params.csv` | Meilleurs hyperparamètres | Optuna | Train CV |
| `results/optimization/optimization_summary.csv` | Synthèse études | Optuna | Train CV |
| `results/optimization/all_trials.csv` | 300 essais | Optuna | Train CV |
| `results/optimization/figures/*` | Figures Optuna | Optuna | Train CV |
| `results/ml/comparison/figures/*` | Figures benchmark | Comparaison | Validation |
| `models/optimized/frozen_models_manifest.json` | Configurations gelées | Optimisé | — |
| `src/models/torch_models.py`, `mlp_model.py` | Architectures DL | Code | — |
| `src/optimization/config.py` | Protocole Optuna | Code | — |

Figures de soutenance générées pour ce rapport (Validation / Optuna CSV
uniquement, sans réentraînement) :

| Graphique | Fichier |
|---|---|
| 1 — MAE | `reports/machine_learning/figures/01_mae_comparison_validation.png` |
| 2 — DA | `reports/machine_learning/figures/02_directional_accuracy_validation.png` |
| 3 — Optuna | `reports/machine_learning/figures/03_optuna_best_mae_evolution.png` |
| 4 — Régimes | `reports/machine_learning/figures/04_regime_mae_validation.png` |
| 5 — MAE vs Position_Changes | `reports/machine_learning/figures/05_mae_vs_position_changes.png` |

Figures déjà disponibles réutilisables :
`results/ml/comparison/figures/01_mae_ranking.png` … `05_training_time.png`,
`results/optimization/figures/optimization_history.png`, etc.

---

## Annexe B — Éléments restant à compléter

Aucun chiffre critique du classement, des hyperparamètres ou des architectures
gelées n'a dû être inventé. Placeholders éventuels pour une version orale
ultérieure :

- `[À COMPLÉTER — diapositive jury : capture d'écran live des figures]`
- `[À COMPLÉTER — temps de parole / transition orale vers D06]`
- `[À COMPLÉTER — éventuelle analyse de sensibilité multi-graines DL]` (non
  présente dans les artefacts actuels)
- La DA de Zero Return dans le ranking est vide par conception ; si le jury
  exige une convention unique, trancher entre « non applicable » et la valeur
  0,0 du script baselines.

---

## Annexe C — Confirmation de préservation

| Artefact | Statut après rédaction du rapport |
|---|---|
| `models/optimized/*` | **Inchangé** (SHA-256 vérifiés) |
| `results/optimization/optuna_studies.db` | **Non modifié** |
| Prévisions des 11 modèles optimisés | **Non modifiées** |
| Jeu Test 2025–2026 | **Non chargé** |
| Optuna / réentraînement | **Non relancés** |
| D06 | **Non commencé** |

*Fin du rapport D05 (version soutenance enrichie).*

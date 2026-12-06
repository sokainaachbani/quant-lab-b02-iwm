# Introduction
Dans cette partie de notre projet QUANT LAB, nous avons travaillé sur l'économétrie de la moyenne.

L'objectif est de prévoir les rendements journaliers de notre actif principal, IWM, en utilisant plusieurs modèles économétriques, puis de comparer leurs performances pour choisir le modèle le plus adapté.
# 1 — Préparation des données économétriques
Cette première étape consiste à préparer les données historiques de IWM et SPY afin de les utiliser dans les modèles économétriques.

Le traitement est réalisé à l'aide du script src/prepare_econometric_data.py, en utilisant le fichier ` data/processed/IWM_SPY.csv`.

Trois variables principales sont préparées :

IWM_Return : rendement journalier de IWM, utilisé comme variable cible à prévoir.

SPY_Return : rendement journalier de SPY, représentant l'actif de référence.

SPY_Return_lag1 : rendement de SPY décalé d'une séance, utilisé comme variable explicative dans le modèle SARIMAX.

Les rendements journaliers sont calculés à partir des prix de clôture ajustés. La variable retardée permet d'utiliser une information déjà connue au moment de la prévision.

À l'issue de cette étape, les données sont préparées et organisées pour être utilisées dans les étapes suivantes de la modélisation économétrique.
# 2. Séparation des données : Train / Validation / Test
Cette étape consiste à diviser les données économétriques en trois ensembles distincts, tout en respectant leur ordre chronologique afin d'éviter toute fuite temporelle.

Le traitement est réalisé à l'aide du script `src/split_econometric_data.py `.

Le découpage adopté est le suivant :


| Ensemble | Période | Nombre d'observations | Utilisation |
|---|---|---:|---|
| Train | 2018–2022 | 1 257 | Entraînement des modèles |
| Validation | 2023–2024 | 502 | Comparaison des modèles et sélection des paramètres |
| Test | 2025–2026 | 459 | Évaluation finale des modèles |

L'ensemble Train est utilisé pour estimer les modèles, tandis que Validation permet de comparer leurs performances et de choisir les meilleures configurations. L'ensemble Test est conservé pour l'évaluation finale, sans intervenir dans la sélection des modèles.

Ce découpage chronologique garantit que les données futures ne sont pas utilisées pour entraîner les modèles sur les périodes précédentes. Les trois ensembles sont ensuite sauvegardés dans le dossier des données économétriques afin d'être utilisés dans les étapes suivantes.

## 2.1 Analyse préliminaire : Stationnarité (ADF) et Autocorrélations (ACF / PACF)

Avant d'estimer les modèles ARIMA, SARIMA et SARIMAX, une analyse préliminaire de type Box-Jenkins a été réalisée **exclusivement sur l'ensemble Train (2018–2022, 1 257 observations)** à l'aide du script `src/run_stationarity_acf_pacf.py` :

### A. Tests de stationnarité Augmented Dickey-Fuller (ADF)

| Série | Spécification | Statistique ADF | p-value | Conclusion (seuil 5 %) |
|---|---|---:|---:|:---|
| `IWM_Close` | Constante (`c`) | -1,5696 | 0,4988 | Non stationnaire |
| `IWM_Close` | Constante + tendance (`ct`) | -1,8030 | 0,7033 | Non stationnaire |
| `SPY_Close` | Constante (`c`) | -1,1443 | 0,6971 | Non stationnaire |
| `SPY_Close` | Constante + tendance (`ct`) | -2,0718 | 0,5619 | Non stationnaire |
| `IWM_Return` | Constante (`c`) | **-11,1368** | **3,18 × 10⁻²⁰** | **Stationnaire** |
| `IWM_Return` | Constante + tendance (`ct`) | **-11,1341** | **1,24 × 10⁻¹⁷** | **Stationnaire** |
| `SPY_Return` | Constante (`c`) | **-10,8614** | **1,44 × 10⁻¹⁹** | **Stationnaire** |
| `SPY_Return` | Constante + tendance (`ct`) | **-10,8600** | **4,13 × 10⁻¹⁷** | **Stationnaire** |

Les prix bruts (`IWM_Close`, `SPY_Close`) ne permettent pas de rejeter l'hypothèse nulle de racine unitaire ($p > 0,05$), alors que les rendements logarithmiques rejettent fortement $H_0$ ($p \ll 0,01$). Ce résultat justifie statistiquement le choix de l'ordre de différenciation **$d = 0$** sur les rendements.

### B. Fonctions ACF et PACF sur `IWM_Return` (Train)

Sur les 1 257 observations de Train, la borne de confiance à 95 % vaut $\pm 1,96 / \sqrt{1257} \approx \pm 0,0553$.
- Les premiers retards significatifs en **ACF** et **PACF** apparaissent dès les ordres **1 et 2** (`ACF(1) = -0,0854`, `ACF(2) = +0,1174`, `PACF(1) = -0,0854`, `PACF(2) = +0,1109`), ce qui justifie les ordres candidats $p, q \in \{0, 1, 2\}$ testés pour ARIMA.
- Le retard **5** (`ACF(5) = +0,0720`, `PACF(5) = +0,0649`) dépasse légèrement la borne de 5 %, motivant l'exploration d'une éventuelle saisonnalité hebdomadaire ($s = 5$) avec SARIMA/SARIMAX, dont la pertinence hors échantillon est ensuite tranchée sur Validation.

Les tableaux complets et le graphique double panneau ont été enregistrés dans `reports/econometrics/results/adf_stationarity_tests.csv`, `reports/econometrics/results/acf_pacf_iwm_train.csv` et `reports/econometrics/figures/acf_pacf_iwm_train.png`.
# 3. Construction le modèles Naive (Baselines)

Cette étape consiste à construire modèle simple servant de références pour évaluer les performances des modèles économétriques plus avancés : ARIMA, SARIMA et SARIMAX.

La réalisation est effectuée à l'aide du fichier `src/models/baseline.py`, tandis que leur exécution est assurée par le script `src/run_baselines.py`.

Le modèle développé est :

- **Naive :** prévoit le prochain rendement en utilisant le dernier rendement observé.

Les prévisions sont générées sur les ensembles Validation et Test, puis sauvegardées dans les fichiers `baseline_validation.csv` et `baseline_test.csv`, dans le dossier `reports/econometrics/results/`.

Ce modèle constitue une référence permettant de vérifier si les modèles économétriques plus avancés apportent une amélioration des performances de prévision.
# 4. Construction et évaluation du modèle ARIMA

Cette étape consiste à construire et à évaluer un modèle ARIMA afin de prévoir les rendements journaliers de l'ETF IWM.

La réalisation du modèle est effectuée dans le fichier `src/models/arima.py`, tandis que son exécution est assurée par le script `src/run_arima.py`.

Plusieurs configurations de paramètres ont été testées sur les données d'apprentissage, puis comparées sur l'ensemble Validation afin d'identifier celle qui présente les meilleures performances.

La configuration retenue est **ARIMA(0,0,1)**, caractérisée par :
- \(p=0\) : absence de composante autorégressive.
- \(d=0\) : aucune différenciation.
- \(q=1\) : une composante moyenne mobile d'ordre 1.

Les prévisions et les résultats comparatifs sont sauvegardés dans le dossier `reports/econometrics/results/`.

Sur la période de Validation, le modèle retenu obtient un MAE de **0,009973**, un RMSE de **0,012901** et une précision directionnelle de **53,19 %**.

Ces résultats permettent d'évaluer la capacité du modèle ARIMA à prévoir les rendements de IWM et de le comparer aux autres modèles étudiés.
# 5. Construction et évaluation du modèle SARIMA

Cette étape consiste à développer un modèle SARIMA afin d'intégrer une composante saisonnière dans la prévision des rendements journaliers de l'ETF IWM.

La réalisation du modèle est effectuée dans le fichier `src/models/sarima.py`, tandis que son exécution est assurée par le script `src/run_sarima.py`.

Plusieurs configurations ont été testées sur les données d'apprentissage et comparées sur l'ensemble Validation afin de sélectionner la configuration la plus adaptée.

La configuration retenue est **SARIMA(1,0,1) × (1,0,1,5)**, avec une période saisonnière de 5 séances, correspondant approximativement à une semaine de cotation boursière.

Ce modèle reprend les composantes ARIMA et ajoute des paramètres saisonniers afin de prendre en compte d'éventuels comportements périodiques dans les rendements.

Les fichiers de prévisions et de comparaison sont sauvegardés dans le dossier `reports/econometrics/results/`.

Sur la période de Validation, le modèle retenu obtient un MAE de **0,010106**, un RMSE de **0,013031** et une précision directionnelle de **47,01 %**.

Ces résultats permettent d'évaluer l'apport de la composante saisonnière et de comparer les performances de SARIMA à celles du modèle ARIMA.
# Étape 6 — Modèle SARIMAX

**Objectif :** améliorer la prévision des rendements journaliers de IWM en intégrant une variable explicative externe.

Le modèle SARIMAX a été développé dans `src/models/sarimax.py` et exécuté à l’aide du script `src/run_sarimax.py`.

La variable explicative utilisée est `SPY_Return_lag1`, correspondant au rendement journalier de SPY retardé d’une séance boursière. Ce décalage permet d’utiliser uniquement une information disponible au moment de la prévision.

Plusieurs configurations ont été testées sur les données d’entraînement, puis comparées sur l’ensemble de validation. La configuration retenue est **SARIMAX(1,0,1) × (1,0,1,5)**.

Les prévisions et les résultats comparatifs ont été enregistrés dans `reports/econometrics/results/`.

Sur l’ensemble de validation, le modèle a obtenu :
- **MAE :** 0,010196
- **RMSE :** 0,013056
- **Directional Accuracy :** 48,01 %

L’évaluation permet de mesurer l’apport de la variable externe SPY par rapport aux modèles précédents.
# Étape 7 — Comparaison des modèles

**Objectif :** comparer les performances des différents modèles de prévision à l’aide de trois indicateurs : MAE, RMSE et Directional Accuracy.

Le script `src/compare_models.py` a été développé afin de regrouper les résultats des modèles Naive, Historical Mean, Moving Average, ARIMA, SARIMA et SARIMAX dans un tableau comparatif.

Les modèles ont été évalués sur les données de validation. Les indicateurs utilisés sont :
- **MAE :** mesure l’erreur absolue moyenne des prévisions.
- **RMSE :** mesure l’importance des erreurs en pénalisant davantage les grandes erreurs.
- **Directional Accuracy :** mesure le pourcentage de prévisions ayant correctement anticipé le sens du rendement (hausse ou baisse).

Les résultats ont été enregistrés dans `reports/econometrics/results/global_model_comparison.csv`.

La comparaison montre que le modèle ARIMA(0,0,1) obtient les meilleures performances sur l'ensemble Validation, avec un MAE de 0,009973, un RMSE de 0,012901 et une précision directionnelle de 53,19 %.

Il est suivi par SARIMA(1,0,1) × (1,0,1,5), SARIMAX(1,0,1) × (1,0,1,5) et Naive.

Ainsi, parmi les quatre modèles étudiés, ARIMA(0,0,1) présente les meilleures performances globales sur la période de Validation et est retenu pour l'évaluation finale sur l'ensemble Test.
| Modèle          | MAE       | RMSE      | Directional Accuracy |
|-----------------|-----------|-----------|----------------------|
| Naive           | 0,013901  | 0,017738  | 48,41 %              |
| ARIMA(0,0,1)    | **0,009973** | **0,012901** | **53,19 %**       |
| SARIMA          | 0,010106  | 0,013031  | 47,01 %              |
| SARIMAX         | 0,010196  | 0,013056  | 48,01 %              |
# Étape 8 — Diagnostic des résidus

**Objectif :** analyser le résidus de modèle afin de vérifier leur qualité statistique et d'identifier d'éventuelles anomalies.

Le script `src/diagnose_residuals.py` a été développé pour réaliser test statistiques :

- **Ljung-Box :** détecter la présence d'autocorrélation dans les résidus.

Les résultats des tests ont été enregistrés dans `reports/econometrics/results/residual_tests.csv`. Les graphiques de diagnostic ont également été générés dans `reports/econometrics/figures/`.

Les résultats obtenus sur les 502 observations de Validation montrent que :


### A. Test de Ljung-Box : autocorrélation

| Modèle | p-value | Interprétation |
|---|---:|---|
| Naive | 0,0000* | Autocorrélation significative |
| ARIMA(0,0,1) | 0,1488 | Pas d'autocorrélation significative détectée |
| SARIMA | 0,0094 | Autocorrélation significative |
| SARIMAX | 0,1532 | Pas d'autocorrélation significative détectée |


**Conclusion :** ARIMA et SARIMAX présentent de meilleurs résultats selon ce test.

# Étape 9 — Évaluation finale sur Test

**Objectif :** évaluer les performances finales des modèles sur des données jamais utilisées pendant l'entraînement et la sélection des paramètres.

Le script `src/run_final_test.py` a été développé pour effectuer l'évaluation sur les **459 observations** de l'ensemble Test, couvrant la période du 02/01/2025 au 30/10/2026.

Les paramètres des modèles sélectionnés précédemment sur l'ensemble de validation ont été conservés, sans effectuer de nouvel ajustement sur les données Test.

Les prévisions et les résultats comparatifs ont été enregistrés dans :
- `reports/econometrics/results/final_test_forecasts.csv`
- `reports/econometrics/results/final_test_comparison.csv`

Les performances ont été évaluées à l'aide des indicateurs MAE, RMSE et Directional Accuracy.

Les résultats montrent que :
Les résultats montrent que :
- ARIMA(0,0,1) obtient le MAE le plus faible : 0,009701.
- SARIMA obtient le RMSE le plus faible : 0,012954.
- SARIMA obtient la meilleure Directional Accuracy : 53,38 %.

Cette évaluation permet de mesurer la capacité de généralisation des modèles sur des données hors apprentissage et de vérifier leurs performances sur une période indépendante.

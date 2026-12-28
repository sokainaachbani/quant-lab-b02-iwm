# B02 · IWM — D06 : Stratégie de trading et backtesting

## 1. Objectif du livrable

L'objectif de ce livrable est de transformer les prévisions de rendement et de risque produites dans le D05 en décisions de trading, puis d'évaluer leurs performances financières à travers un moteur de backtesting intégrant les contraintes réelles d'exécution.

Le modèle retenu est la combinaison de Random Forest pour la prévision du rendement et de GARCH(1,1) pour l'estimation du risque conditionnel.

La problématique spécifique au binôme B02 est la suivante :

> Une prévision de rendement exploitable survit-elle aux épisodes de turbulence des petites capitalisations américaines ?

L'expérience distinctive consiste à comparer les performances de la stratégie en périodes de faible et de forte volatilité, avec une attention particulière portée à la robustesse hors échantillon et au turnover.

L'ensemble des expériences présentées dans ce livrable est réalisé sur les données de validation. L’évaluation finale de cette stratégie sur Test reste à réaliser une fois ses règles et paramètres fixés et datés.

---

## 2. Données utilisées

Les données utilisées proviennent des livrables précédents.

| Fichier | Description |
|---|---|
| [B02_RF_GARCH_validation.csv](../reports/risk_ml/B02_RF_GARCH_validation.csv) | Prévisions de rendement, volatilité conditionnelle, VaR, ES et régimes de volatilité |
| [validation.csv](../data/processed/econometric_splits/validation.csv) | Prix historiques d'ouverture et de clôture de l'ETF IWM |

### 2.1. Description des principales variables

| Variable | Description |
|---|---|
| Date | Date de décision après la clôture |
| Target_Date | Date de la séance suivante |
| Prevision | Rendement logarithmique prévu par Random Forest |
| Prevision_simple | Prévision convertie en rendement simple |
| Sigma | Écart-type conditionnel prévu par GARCH(1,1) |
| VaR_95, VaR_99 | Value at Risk prévisionnelle |
| ES_95, ES_99 | Expected Shortfall prévisionnelle |
| IWM_Vol_20 | Volatilité historique sur 20 séances |
| Regime | Régime de volatilité High ou Low |
| Close_t | Prix de clôture à la date de décision |
| Open_t1 | Prix d'ouverture de la séance suivante |
| Close_t1 | Prix de clôture de la séance suivante |

### 2.2. Vérification des données

Les contrôles réalisés avant le backtesting donnent les résultats suivants.

| Contrôle | Résultat |
|---|---:|
| Nombre de prévisions | 501 |
| Nombre de séances de prix | 502 |
| Première décision | 03/01/2023 |
| Dernière décision | 30/12/2024 |
| Première exécution possible | 04/01/2023 |
| Dernière valorisation | 31/12/2024 |
| Valeurs manquantes | 0 |
| Doublons | 0 |
| Prix invalides | 0 |
| Volatilités invalides | 0 |
| Erreurs de calendrier | 0 |
| Observations en régime Low | 323 |
| Observations en régime High | 178 |

La synchronisation des données permet d'obtenir un tableau final de 501 observations et 17 variables.

Fichier généré : [backtest_validation.csv](../data/processed/backtest/backtest_validation.csv).

---

## 3. Préparation des données et prévention du data leakage

La simulation respecte strictement l'ordre chronologique des informations disponibles.

1. Après la clôture à la date t, la stratégie utilise les prévisions de rendement et de risque ainsi que l'état du portefeuille.
2. Le signal de trading et la fraction cible du portefeuille sont déterminés à cette date.
3. L'ordre est exécuté à l'ouverture de la séance suivante t+1.
4. Le portefeuille est valorisé à la clôture de t+1.
5. Les transactions, les coûts et les performances sont enregistrés dans le journal.

Les prix d'ouverture et de clôture futurs ne participent pas à la génération du signal.

La colonne `Target_Date` étant déjà décalée d'une séance dans le D05, aucun décalage supplémentaire n'est appliqué.

### 3.1. Conversion des rendements

Les prévisions fournies par Random Forest étant exprimées en rendements logarithmiques, elles sont converties sur l'échelle des rendements simples.

$$
\hat{r}_{t+1} = e^{\hat{r}_{log,t+1}} - 1
$$

Cette transformation donne une équivalence sur l’échelle des rendements simples. Elle ne fournit pas à elle seule une estimation du rendement moyen entre l’ouverture et la clôture. Le seuil de 0,20 % filtre les signaux. Son franchissement ne garantit pas que les frais seront couverts.

### 3.2. Décomposition des rendements

Trois rendements sont calculés afin de distinguer les variations de prix pendant la nuit et pendant la séance.

**Rendement overnight**

$$
R_{overnight,t+1} = \frac{Open_{t+1}}{Close_t} - 1
$$

**Rendement intraday**

$$
R_{intraday,t+1} = \frac{Close_{t+1}}{Open_{t+1}} - 1
$$

**Rendement de clôture à clôture**

$$
R_{close,t+1} = \frac{Close_{t+1}}{Close_t} - 1
$$

Seules les positions détenues avant l'ouverture bénéficient ou subissent les variations overnight.

Cette distinction est importante puisque Random Forest prévoit un rendement de clôture à clôture, alors qu'une nouvelle transaction est exécutée à l'ouverture suivante.

---

## 4. Définition de la stratégie de trading

La stratégie combine les prévisions de rendement de Random Forest et les prévisions de volatilité de GARCH(1,1).

Random Forest intervient dans la décision d'investissement, tandis que GARCH intervient dans le dimensionnement dynamique de la position.

### 4.1. Paramètres de la stratégie

| Paramètre | Valeur |
|---|---:|
| Actif principal | IWM |
| Capital initial | 100 000 USD |
| Fréquence | Journalière |
| Frais de transaction | 0,05 % |
| Glissement | 0,05 % |
| Coût total par côté | 0,10 % |
| Seuil d'achat | 0,20 % |
| Volatilité cible annuelle | 15 % |
| Bande de renforcement | 5 points de pourcentage |
| Exposition minimale | 0 % |
| Exposition maximale | 100 % |
| Nombre de séances annuelles | 252 |
| Taux sans risque | 0 % |
| Vente à découvert | Interdite |
| Effet de levier | Interdit |

Le seuil d'achat, la volatilité cible et la bande de renforcement constituent les choix méthodologiques retenus pour cette version de la stratégie.

### 4.2. Seuil d'entrée

Le seuil d'achat est défini à partir du coût estimé d'un aller-retour.

$$
Seuil = 2 \times (Frais + Glissement)
$$

$$
Seuil = 2 \times (0.0005 + 0.0005) = 0.002
$$

Une nouvelle position peut être ouverte lorsque le rendement prévu dépasse strictement 0,20 %.

Ce seuil constitue un filtre de décision destiné à limiter les transactions dont l'avantage attendu est insuffisant pour couvrir les coûts estimés.

### 4.3. Dimensionnement dynamique des positions

La volatilité journalière prévue par GARCH est annualisée selon la formule suivante.

$$
\sigma_{annuelle,t} = \sigma_t \sqrt{252}
$$

La fraction cible du portefeuille est calculée selon une approche de ciblage de volatilité.

$$
w_t^* = \min\left(1,\frac{0.15}{\sigma_t\sqrt{252}}\right)
$$

La cible de 15 % concerne le dimensionnement d’une position ouverte. L’exposition peut être nulle quand le filtre RF interdit l’achat. La volatilité annuelle réalisée du portefeuille peut donc rester très inférieure à cette cible. Seule la variable `Sigma` intervient dans le dimensionnement. La VaR et l’ES prévisionnelles servent au suivi du risque.

| Volatilité journalière prévue | Exposition cible |
|---:|---:|
| 0,50 % | 100,00 % |
| 1,00 % | 94,49 % |
| 1,50 % | 62,99 % |
| 2,00 % | 47,25 % |
| 2,50 % | 37,80 % |

Une bande de renforcement de 5 points de pourcentage est également appliquée afin de limiter les ajustements de faible amplitude et les coûts associés.

### 4.4. Règles de décision

Les règles sont appliquées dans l'ordre de priorité suivant.

| Priorité | Condition | Signal | Décision |
|---:|---|---|---|
| 1 | Position existante et prévision négative ou nulle | SELL | Vente totale |
| 2 | Exposition actuelle supérieure à la cible GARCH | REDUCE | Vente partielle |
| 3 | Aucune position et prévision supérieure à 0,20 % | BUY | Achat |
| 4 | Prévision supérieure à 0,20 % et augmentation cible d'au moins 5 points | BUY | Renforcement |
| 5 | Position existante sans autre condition satisfaite | HOLD | Conservation |
| 6 | Aucune position et seuil d'entrée non franchi | CASH | Maintien en liquidités |

Le maintien en liquidités est autorisé lorsque les conditions d'investissement ne sont pas satisfaites.

Implémentation : [strategy.py](../src/strategy.py).

---

## 5. Moteur de backtesting

Le moteur simule chronologiquement l'évolution du portefeuille en tenant compte des prévisions, des positions détenues, des prix d'exécution et des coûts de transaction.

### 5.1. Fonctionnement du moteur

```mermaid
flowchart TD
    A["Clôture à la date t"] --> B["Prévisions RF et GARCH"]
    B --> C["Calcul de l'exposition actuelle"]
    C --> D["Génération du signal"]
    D --> E["Ouverture à t+1"]
    E --> F{"Décision"}
    F -->|BUY| G["Achat de parts"]
    F -->|SELL ou REDUCE| H["Vente de parts"]
    F -->|HOLD ou CASH| I["Aucune transaction"]
    G --> J["Déduction des coûts"]
    H --> J
    I --> K["Valorisation à la clôture"]
    J --> K
    K --> L["Enregistrement dans le journal"]
```

### 5.2. Gestion du portefeuille

Le capital du portefeuille est calculé à partir des liquidités disponibles et de la valeur des parts détenues.

$$
Capital_t = Cash_t + Q_t \times Close_t
$$

Les quantités échangées sont exprimées en parts entières.

Le montant d'une transaction est défini par :

$$
Montant = |\Delta Q| \times Open_{t+1}
$$

Les coûts de transaction sont calculés sur le montant réellement échangé.

$$
Couts = Montant \times (Frais + Glissement)
$$

Le glissement est comptabilisé comme un coût monétaire équivalent afin d'éviter une double déduction.

Les gains nets sont décomposés de la manière suivante.

$$
PnL_{net} = PnL_{overnight} + PnL_{intraday} - Couts
$$

Cette décomposition permet de vérifier la cohérence comptable du portefeuille à chaque séance.

Les éventuelles positions encore ouvertes à la fin de la période sont valorisées au dernier prix de clôture, sans liquidation forcée.

### 5.3. Répartition des signaux

| Signal | Nombre |
|---|---:|
| CASH | 436 |
| BUY | 23 |
| SELL | 21 |
| HOLD | 16 |
| REDUCE | 5 |
| **Total** | **501** |

Le moteur a exécuté 49 transactions, dont 23 achats et 26 ventes. Les ventes comprennent 21 liquidations totales et 5 réductions de position.

Les 23 achats correspondent à 21 entrées et 2 renforcements. Le portefeuille détient des parts après l’ouverture pendant 44 séances sur 501. L’exposition moyenne sur ces 44 séances atteint 63,60 %, contre 5,59 % sur toutes les séances. Un jour de vente à l’ouverture peut encore générer un gain ou une perte pendant la nuit précédente.

### 5.4. Résultats du backtesting

| Indicateur | Résultat |
|---|---:|
| Capital initial | 100 000,00 USD |
| Capital final | 103 873,11 USD |
| Gain net | 3 873,11 USD |
| Rendement cumulé | 3,8731 % |
| Nombre de transactions | 49 |
| Frais de transaction | 1 431,31 USD |
| Glissement | 1 431,31 USD |
| Coûts totaux | 2 862,62 USD |
| Turnover cumulé | 28,2373 |
| Drawdown maximal | -5,0367 % |

**Exemple du premier achat.** Le 5 janvier 2023 à la clôture, la prévision convertie atteint 0,2030 %, juste au-dessus du seuil de 0,20 %. Le risque journalier prévu est de 1,3758 %, pour une exposition cible de 68,68 %. Le 6 janvier à l’ouverture, le moteur achète 409 parts pour 68 581,95 USD et déduit 68,58 USD de coûts. Le portefeuille ne détenait aucune part pendant la nuit. La variation intrajournalière apporte 892,00 USD avant coûts. Le capital en clôture atteint 100 823,41 USD. Les montants affichés sont arrondis après calcul.

### 5.5. Vérification des contraintes

| Contrôle | Nombre d'anomalies |
|---|---:|
| Liquidités négatives | 0 |
| Positions négatives | 0 |
| Exposition supérieure à 100 % | 0 |
| Valeurs manquantes | 0 |

![Transactions et exposition](../reports/backtest/figures/02_transactions.png)

Implémentation : [backtest.py](../src/backtest.py).

Fichiers générés :

- [journal_validation.csv](../reports/backtest/journal_validation.csv) : journal complet des 501 séances.
- [trades_validation.csv](../reports/backtest/trades_validation.csv) : journal des 49 transactions exécutées.

---

## 6. Comparaison avec les stratégies de référence

Deux stratégies de référence sont utilisées conformément au cahier des charges.

### 6.1. Buy & Hold

La stratégie Buy & Hold consiste à acheter le nombre maximal de parts IWM à la première ouverture disponible, puis à conserver ces parts jusqu'à la fin de la période.

- Nombre de parts achetées : 598.
- Liquidités restantes : 15,23 USD.
- Coûts totaux : 99,88 USD.
- Capital final : 129 799,47 USD.

### 6.2. Cash

La stratégie Cash consiste à conserver la totalité du capital initial en liquidités, sans effectuer de transaction.

Le taux de rémunération des liquidités est fixé à zéro.

### 6.3. Comparaison globale

Les trois stratégies utilisent le même moteur, le même capital initial, le même calendrier et les mêmes conventions de coûts.

| Indicateur | RF + GARCH | Buy & Hold | Cash |
|---|---:|---:|---:|
| Capital initial (USD) | 100 000,00 | 100 000,00 | 100 000,00 |
| Capital final (USD) | 103 873,11 | 129 799,47 | 100 000,00 |
| Gain net (USD) | 3 873,11 | 29 799,47 | 0,00 |
| Rendement cumulé | 3,8731 % | 29,7995 % | 0 % |
| Transactions | 49 | 1 | 0 |
| Coûts totaux (USD) | 2 862,62 | 99,88 | 0,00 |
| Turnover cumulé | 28,2373 | 0,9988 | 0 |
| Drawdown maximal | -5,0367 % | -17,9829 % | 0 % |
| Exposition moyenne | 5,5856 % | 99,9865 % | 0 % |

![Evolution du capital et drawdown](../reports/backtest/figures/01_capital_drawdown.png)

La stratégie Buy & Hold présente la meilleure rentabilité sur la période de validation. La stratégie RF + GARCH présente une diminution du drawdown maximal, accompagnée d'une exposition moyenne au marché beaucoup plus faible.

Implémentation : [benchmarks.py](../src/benchmarks.py).

---

## 7. Évaluation des performances financières

### 7.1. Indicateurs utilisés

**Rendement annualisé**

$$
R_{annuel} =
\left(\frac{Capital_{final}}{Capital_{initial}}\right)^{252/N}-1
$$

**Volatilité annualisée**

$$
\sigma_{annuelle} = \sigma_{journaliere}\sqrt{252}
$$

**Ratio de Sharpe**

$$
Sharpe = \frac{\overline{R}-R_f}{\sigma_R}\sqrt{252}
$$

Le taux sans risque est fixé à zéro.

**Drawdown maximal**

$$
MDD = \min_t \left(
\frac{Capital_t}{\max_{s \leq t} Capital_s}-1
\right)
$$

**Turnover**

$$
Turnover_t =
\frac{Montant\ échange_t}{Capital\ avant\ transaction_t}
$$

Le turnover cumulé correspond à la somme des turnovers journaliers, achats et ventes compris.

**Value at Risk et Expected Shortfall**

Les mesures de VaR et d'Expected Shortfall historiques sont calculées sur les pertes journalières nettes du portefeuille aux niveaux de confiance de 95 % et 99 %.

Elles complètent les mesures prévisionnelles de risque obtenues avec GARCH dans le D05.

### 7.2. Résultats financiers

| Indicateur | RF + GARCH | Buy & Hold | Cash |
|---|---:|---:|---:|
| Nombre de séances | 501 | 501 | 501 |
| Rendement cumulé | 3,8731 % | 29,7995 % | 0 % |
| Rendement annualisé | 1,9298 % | 14,0186 % | 0 % |
| Volatilité annualisée | 3,1059 % | 20,3968 % | 0 % |
| Ratio de Sharpe | 0,6309 | 0,7450 | N/D |
| Drawdown maximal | -5,0367 % | -17,9829 % | 0 % |
| Pire rendement journalier | -1,0322 % | -4,4267 % | 0 % |
| VaR 95 % | 0,0725 % | 1,7887 % | 0 % |
| ES 95 % | 0,4751 % | 2,6483 % | 0 % |
| VaR 99 % | 0,7270 % | 3,0576 % | 0 % |
| ES 99 % | 0,8942 % | 3,7076 % | 0 % |
| Turnover moyen journalier | 5,6362 % | 0,1994 % | 0 % |

Le ratio de Sharpe de la stratégie Cash est indéfini en raison de sa volatilité nulle.

Les résultats montrent que la stratégie RF + GARCH présente une volatilité et des pertes extrêmes inférieures à celles du Buy & Hold. Cependant, son ratio de Sharpe reste inférieur sur l'ensemble de la validation.

La faible exposition moyenne de la stratégie constitue un facteur important dans l'interprétation de cette réduction du risque.

### 7.3. Stabilité temporelle

| Stratégie | Année | Séances | Rendement cumulé | Sharpe | Drawdown maximal |
|---|---:|---:|---:|---:|---:|
| RF + GARCH | 2023 | 249 | -1,8317 % | -0,5784 | -3,9626 % |
| RF + GARCH | 2024 | 252 | 5,8112 % | 1,8670 | -1,1700 % |
| Buy & Hold | 2023 | 249 | 16,5346 % | 0,8717 | -17,9829 % |
| Buy & Hold | 2024 | 252 | 11,3827 % | 0,6227 | -10,0701 % |
| Cash | 2023 | 249 | 0 % | N/D | 0 % |
| Cash | 2024 | 252 | 0 % | N/D | 0 % |

La stratégie RF + GARCH présente une performance négative en 2023 et positive en 2024. Cette variation souligne une limite de stabilité temporelle et justifie une analyse complémentaire selon les régimes de volatilité.

Implémentation : [performance.py](../src/performance.py).

---

## 8. Expérience distinctive B02 : analyse des régimes de volatilité

### 8.1. Définition des régimes

Les régimes de volatilité sont définis à partir de la volatilité historique d'IWM sur 20 séances.

Le seuil correspond à la médiane calculée exclusivement sur les données d'apprentissage, soit environ 1,3513 %.

| Régime | Condition | Observations | Proportion |
|---|---|---:|---:|
| Low | Volatilité inférieure ou égale au seuil | 323 | 64,47 % |
| High | Volatilité supérieure au seuil | 178 | 35,53 % |

La classification fournie par le D05 est conservée sans recalcul du seuil sur la validation.

Les performances sont regroupées selon le régime connu à la date de décision. Le portefeuille reste continu lors des changements de régime afin de préserver la cohérence des positions et des transactions.

### 8.2. Comparaison des performances de RF + GARCH

| Indicateur | Low | High |
|---|---:|---:|
| Nombre de séances | 323 | 178 |
| Séances avec exposition après ouverture | 22 | 22 |
| Rendement moyen net (pb/séance) | -0,0754 | 2,3253 |
| Rendement cumulé | -0,2983 % | 4,1839 % |
| Volatilité annualisée | 2,9470 % | 3,3701 % |
| Sharpe | -0,0644 | 1,7388 |
| Drawdown maximal | -4,6076 % | -2,0716 % |
| Pire rendement journalier | -1,0322 % | -0,9639 % |
| Gain net (USD) | -384,81 | 4 257,91 |
| Transactions | 28 | 21 |
| Coûts totaux (USD) | 1 879,17 | 983,46 |
| Turnover cumulé | 18,5875 | 9,6499 |
| Turnover moyen journalier | 5,7546 % | 5,4213 % |
| Exposition moyenne | 4,9913 % | 6,6640 % |
| VaR 95 % | 0,0257 % | 0,0859 % |
| ES 95 % | 0,4764 % | 0,4713 % |
| VaR 99 % | 0,7210 % | 0,9466 % |
| ES 99 % | 0,8446 % | 0,9563 % |

Les rendements cumulés et les drawdowns par régime sont calculés sur les seules séances appartenant au régime considéré, en conservant leur ordre chronologique.

### 8.3. Comparaison avec Buy & Hold

| Indicateur | RF + GARCH Low | Buy & Hold Low | RF + GARCH High | Buy & Hold High |
|---|---:|---:|---:|---:|
| Rendement cumulé | -0,2983 % | -1,7215 % | 4,1839 % | 32,0732 % |
| Sharpe | -0,0644 | 0,0307 | 1,7388 | 1,9575 |
| Drawdown maximal | -4,6076 % | -20,5319 % | -2,0716 % | -9,9177 % |
| Rendement net moyen (pb) | -0,0754 | 0,2417 | 2,3253 | 16,5324 |

Un point de base (pb) correspond à 0,01 %.

![Comparaison des rendements par regime](../reports/backtest/figures/03_regimes.png)

![Comparaison du turnover par regime](../reports/backtest/figures/04_turnover.png)

La stratégie RF + GARCH réalise sa meilleure performance en période de forte volatilité, avec un rendement cumulé de 4,1839 % et un ratio de Sharpe de 1,7388.

En période de faible volatilité, la stratégie présente une perte nette de 384,81 USD, accompagnée de coûts de transaction relativement importants.

### 8.4. Analyse de l'exploitabilité des prévisions

L'analyse porte sur les séances pour lesquelles le rendement prévu dépasse le seuil d'entrée de 0,20 %.

| Indicateur | Low | High |
|---|---:|---:|
| Nombre de séances | 323 | 178 |
| Prévisions supérieures au seuil | 14 | 11 |
| Fréquence des prévisions favorables | 4,33 % | 6,18 % |
| Rendement intraday moyen après dépassement du seuil (pb) | 20,6928 | -10,5019 |
| Rendement intraday moyen de toutes les séances (pb) | -5,2848 | 5,6945 |

![Exploitabilite des previsions](../reports/backtest/figures/07_previsions.png)

En régime Low, les prévisions favorables sont suivies d'un rendement intrajournalier brut moyen positif de 20,69 points de base.

En régime High, ce rendement devient négatif et atteint -10,50 points de base.

Les 25 prévisions dépassant le seuil ne correspondent pas systématiquement à des achats exécutés puisque la décision dépend également de l'état du portefeuille et des contraintes de risque.

Ces résultats mettent en évidence la nécessité d'étudier l'origine des gains réalisés par la stratégie.

Implémentation : [regime_analysis.py](../src/regime_analysis.py).

---

## 9. Analyse de sensibilité aux coûts de transaction

### 9.1. Scénarios considérés

Conformément au cahier des charges, deux scénarios de coûts sont étudiés.

| Paramètre | Coûts normaux | Coûts doublés |
|---|---:|---:|
| Frais de transaction | 0,05 % | 0,10 % |
| Glissement | 0,05 % | 0,10 % |
| Coût total par côté | 0,10 % | 0,20 % |
| Coût estimé aller-retour | 0,20 % | 0,40 % |

Les règles de décision, les prévisions et les paramètres de dimensionnement sont conservés.

Le seuil d'entrée reste fixé à 0,20 % afin de mesurer la sensibilité de la stratégie initiale à une augmentation des coûts d'exécution, sans réoptimisation.

### 9.2. Résultats globaux

| Stratégie | Scénario | Rendement cumulé | Sharpe | Transactions | Coûts (USD) | Gain net (USD) |
|---|---|---:|---:|---:|---:|---:|
| RF + GARCH | Normal | 3,8731 % | 0,6309 | 49 | 2 862,62 | 3 873,11 |
| RF + GARCH | Doublé | 0,9778 % | 0,1710 | 49 | 5 643,95 | 977,77 |
| Buy & Hold | Normal | 29,7995 % | 0,7450 | 1 | 99,88 | 29 799,47 |
| Buy & Hold | Doublé | 29,6499 % | 0,7425 | 1 | 199,44 | 29 649,92 |
| Cash | Normal | 0 % | N/D | 0 | 0,00 | 0,00 |
| Cash | Doublé | 0 % | N/D | 0 | 0,00 | 0,00 |

![Sensibilite aux couts](../reports/backtest/figures/05_couts.png)

Le doublement des coûts entraîne une diminution du rendement cumulé de RF + GARCH de 2,8953 points de pourcentage.

Le gain net passe de 3 873,11 USD à 977,77 USD, soit une diminution de 74,75 %.

Cette sensibilité s'explique notamment par le turnover élevé de la stratégie, qui atteint 28,2373 sur la période de validation.

### 9.3. Sensibilité selon les régimes

| Régime | Coûts normaux | Coûts doublés | Variation en points |
|---|---:|---:|---:|
| Low | -0,2983 % | -2,1337 % | -1,8354 |
| High | 4,1839 % | 3,1794 % | -1,0046 |

La stratégie conserve une rentabilité positive en période de forte volatilité malgré le doublement des coûts.

En période de faible volatilité, les pertes augmentent sous l'effet des coûts supplémentaires.

### 9.4. Décomposition des gains et pertes

| Composante (USD) | Global | Low | High |
|---|---:|---:|---:|
| Gains overnight | 2 933,10 | -2 086,19 | 5 019,29 |
| Gains intraday | 3 802,63 | 3 580,55 | 222,08 |
| Coûts déduits | -2 862,62 | -1 879,17 | -983,46 |
| **Gain net** | **3 873,11** | **-384,81** | **4 257,91** |

![Decomposition des gains](../reports/backtest/figures/06_decomposition.png)

En période de forte volatilité, environ 95,76 % des gains bruts proviennent des variations overnight.

Cette observation explique pourquoi la stratégie peut présenter une rentabilité positive en régime High malgré un rendement intrajournalier moyen négatif après les prévisions favorables.

En période de faible volatilité, les gains intraday sont absorbés par les pertes overnight et les coûts de transaction.

Implémentation : [run_backtest.py](../src/run_backtest.py).

---

### 9.5. Réponse à la question B02

Sur Validation, RF + GARCH gagne 4,18 % sur les séances classées High et perd 0,30 % sur les séances Low. Les rendements de ces deux sous-séries se composent multiplicativement. La contribution en dollars s’additionne. Le résultat positif en régime High vient surtout des nuits pendant lesquelles une position était déjà ouverte. Dans ce régime, les 11 prévisions supérieures au seuil sont suivies en moyenne d’un rendement brut de −10,50 points de base entre l’ouverture et la clôture. Le signal seul fournit donc peu d’éléments en faveur d’un avantage intrajournalier en période de turbulence.

Les trois meilleures séances en résultat net, les 23 avril, 9 février et 8 février 2024, totalisent 3 500,64 USD, soit 90,38 % du bénéfice net cumulé. Ce rapprochement décrit la concentration des gains sur la période observée. Il ne simule pas une stratégie qui aurait exclu ces journées. La variabilité entre les deux années et la sensibilité aux frais invitent à rester prudent avant l’évaluation finale.

## 10. Tests automatiques et validation du moteur

Les tests automatiques sont développés avec pytest afin de vérifier la conformité du moteur aux contraintes du cahier des charges.

Les vérifications utilisent des données fictives contrôlées ainsi que les données réelles de validation.

| Test | Élément vérifié | Résultat |
|---|---|---|
| test_costs_and_capital[1-999] | Frais et glissement normaux | PASSED |
| test_costs_and_capital[2-998] | Coûts doublés | PASSED |
| test_timing | Exécution à l'ouverture suivante | PASSED |
| test_invalid_calendar[0] | Rejet d'une exécution le jour de la décision | PASSED |
| test_invalid_calendar[1] | Détection d'une rupture du calendrier | PASSED |
| test_no_future_prices_in_signal | Indépendance du signal vis-à-vis des prix futurs | PASSED |
| test_threshold_and_risk | Seuil d'achat et dimensionnement GARCH | PASSED |
| test_benchmarks | Vérification de Buy & Hold et Cash | PASSED |
| test_validation | Cohérence des données, du capital et de l'exposition | PASSED |

### 10.1. Vérification de l'absence de fuite temporelle

Deux contrôles complémentaires sont réalisés.

- La modification des prix futurs ne doit pas modifier le signal et la fraction cible décidés à la clôture précédente.
- Les résultats des 250 premières observations d'un backtest partiel doivent être identiques aux 250 premières observations du backtest complet.

Ces contrôles vérifient l'indépendance temporelle du moteur dans les scénarios testés. La disponibilité temporelle des variables utilisées pour entraîner les modèles relève également des contrôles réalisés dans les livrables précédents.


## 11. Organisation des scripts et des résultats

### 11.1. Scripts Python

| Script | Fonction |
|---|---|
| [check_d06_data.py](../src/check_d06_data.py) | Vérification des données |
| [prepare_backtest.py](../src/prepare_backtest.py) | Préparation et synchronisation des données |
| [strategy.py](../src/strategy.py) | Définition des règles de trading |
| [backtest.py](../src/backtest.py) | Moteur de simulation et gestion du portefeuille |
| [benchmarks.py](../src/benchmarks.py) | Stratégies Buy & Hold et Cash |
| [performance.py](../src/performance.py) | Calcul des métriques financières |
| [regime_analysis.py](../src/regime_analysis.py) | Analyse comparative High et Low |
| [run_backtest.py](../src/run_backtest.py) | Analyse de sensibilité aux coûts |
| [backtest_figures.py](../src/backtest_figures.py) | Génération des visualisations |
| [test_backtest.py](../tests/test_backtest.py) | Tests automatiques |

### 11.2. Fichiers CSV générés

| Fichier | Contenu |
|---|---|
| [backtest_validation.csv](../data/processed/backtest/backtest_validation.csv) | Données synchronisées du backtesting |
| [journal_validation.csv](../reports/backtest/journal_validation.csv) | Journal complet RF + GARCH |
| [trades_validation.csv](../reports/backtest/trades_validation.csv) | Transactions exécutées |
| [buy_and_hold_validation.csv](../reports/backtest/buy_and_hold_validation.csv) | Journal Buy & Hold |
| [cash_validation.csv](../reports/backtest/cash_validation.csv) | Journal Cash |
| [comparison_validation.csv](../reports/backtest/comparison_validation.csv) | Comparaison des trois stratégies |
| [performance_validation.csv](../reports/backtest/performance_validation.csv) | Métriques financières globales |
| [performance_by_year_validation.csv](../reports/backtest/performance_by_year_validation.csv) | Stabilité temporelle |
| [performance_by_regime_validation.csv](../reports/backtest/performance_by_regime_validation.csv) | Performances selon les régimes |
| [cost_sensitivity_validation.csv](../reports/backtest/cost_sensitivity_validation.csv) | Sensibilité aux coûts |
| [journal_costs_validation.csv](../reports/backtest/journal_costs_validation.csv) | Journaux des deux scénarios de coûts |

### 11.3. Visualisations générées

Les sept figures sont disponibles dans le dossier [figures](../reports/backtest/figures/).

| Figure | Description |
|---|---|
| [01_capital_drawdown.png](../reports/backtest/figures/01_capital_drawdown.png) | Évolution du capital et drawdown |
| [02_transactions.png](../reports/backtest/figures/02_transactions.png) | Transactions et exposition |
| [03_regimes.png](../reports/backtest/figures/03_regimes.png) | Rendements selon les régimes |
| [04_turnover.png](../reports/backtest/figures/04_turnover.png) | Turnover selon les régimes |
| [05_couts.png](../reports/backtest/figures/05_couts.png) | Sensibilité aux coûts doublés |
| [06_decomposition.png](../reports/backtest/figures/06_decomposition.png) | Décomposition des gains |
| [07_previsions.png](../reports/backtest/figures/07_previsions.png) | Analyse de l'exploitabilité des prévisions |

---

# 12. Évaluation finale de la stratégie sur les données de Test

## 12.1. Objectif de l'évaluation finale

Après la conception et l'évaluation de la stratégie sur les données de validation, nous avons réalisé un backtesting final sur les données de Test afin d'évaluer sa capacité de généralisation hors échantillon.

Cette étape permet de :

- Vérifier la rentabilité de la stratégie sur une période indépendante.
- Évaluer la robustesse des règles de décision retenues.
- Comparer les performances avec les stratégies de référence.
- Étudier le comportement de la stratégie selon les régimes de volatilité.
- Mesurer la sensibilité aux coûts de transaction.
- Répondre à la problématique spécifique du binôme B02.

## 12.2. Gel de la stratégie et protocole expérimental

Afin d'éviter toute optimisation rétrospective sur les données de Test, nous avons conservé les modèles, les paramètres et les règles de décision précédemment définis.

Aucun réentraînement ni ajustement des hyperparamètres n'a été effectué sur les données de Test.

| Paramètre | Valeur |
|---|---|
| Version de la stratégie gelée | B02-D08-v1 |
| Date du gel (UTC) | 27/12/2026 à 14:10:32 |
| Actif principal | IWM |
| Modèle de rendement | Random Forest optimisé |
| Modèle de risque | GARCH(1,1) |
| Capital initial | 100 000 USD |
| Fréquence | Journalière |
| Frais de transaction | 0,05 % |
| Glissement | 0,05 % |
| Seuil d'achat | 0,20 % |
| Volatilité cible annuelle | 15 % |
| Bande de renforcement | 5 points de pourcentage |
| Exposition minimale | 0 % |
| Exposition maximale | 100 % |
| Taux sans risque | 0 % |
| Vente à découvert | Interdite |
| Effet de levier | Interdit |

Les mêmes conventions d'exécution, de valorisation et de calcul des performances sont conservées afin de garantir la comparabilité des résultats.

## 12.3. Vérification de la reproductibilité

Avant l'évaluation finale, nous avons reproduit les résultats obtenus sur les données de validation afin de vérifier la cohérence du moteur de backtesting et des prévisions utilisées.

| Contrôle | Résultat |
|---|---:|
| Variables explicatives | 30 |
| Prévisions Random Forest vérifiées | 501 |
| Mises à jour GARCH vérifiées | 500 |
| Nombre de décisions | 501 |
| Nombre de transactions | 49 |
| Capital final (USD) | 103 873,11 |
| Rendement cumulé | 3,8731 % |

Les résultats obtenus correspondent aux résultats précédemment observés sur la validation. Cette vérification a été réalisée avant l'ouverture du jeu de Test par le script d'évaluation finale.

## 12.4. Préparation des données de Test

Les données de Test correspondent à une période chronologiquement postérieure aux périodes d'apprentissage et de validation.

| Ensemble | Première séance | Dernière séance | Observations |
|---|---|---|---:|
| Train | 04/01/2018 | 30/12/2022 | 1 257 |
| Validation | 03/01/2023 | 31/12/2024 | 502 |
| Test | 02/01/2025 | 30/10/2026 | 459 |

Les 459 observations du jeu de Test permettent de construire 458 couples de séances consécutives, chaque décision nécessitant une séance suivante pour son exécution et sa valorisation.

La préparation des données comprend les opérations suivantes :

- Vérification de la continuité chronologique des données.
- Contrôle des valeurs manquantes et des doublons sur les prix utilisés.
- Vérification du calendrier des séances boursières.
- Reconstruction des 30 variables explicatives à partir de l'historique disponible.
- Génération des prévisions de rendement par Random Forest.
- Actualisation récursive de la volatilité conditionnelle par GARCH(1,1).
- Conversion des rendements logarithmiques en rendements simples.
- Classification des séances selon les régimes de volatilité.
- Synchronisation des prévisions avec les prix d'ouverture et de clôture.

L'historique précédant la période de Test est conservé pour permettre le calcul des indicateurs retardés et assurer la continuité de la volatilité conditionnelle GARCH.

Le seuil de classification des régimes reste celui calculé exclusivement sur les données d'apprentissage, soit environ 1,3513 %.

**Fichier généré :** `reports/backtest_test/backtest_test.csv`.

## 12.5. Exécution du backtesting final

Le backtesting final repose sur le même moteur de simulation et les mêmes règles de décision que ceux utilisés sur la validation.

Pour chaque séance, les opérations suivantes sont réalisées dans l'ordre chronologique :

1. Génération des prévisions de rendement et de volatilité après la clôture de la séance t.
2. Détermination du signal de trading et de l'exposition cible.
3. Exécution éventuelle de l'ordre à l'ouverture de la séance t+1.
4. Déduction des frais de transaction et du glissement.
5. Actualisation des liquidités et des quantités détenues.
6. Valorisation du portefeuille à la clôture de la séance t+1.
7. Enregistrement des décisions, des transactions et des performances.

Les prix futurs ne participent pas à la génération des signaux de trading.

Les trois stratégies RF + GARCH, Buy & Hold et Cash sont évaluées sur le même calendrier, avec le même capital initial et les mêmes conventions de coûts.

**Fichiers générés :**

- `journal_test.csv` : journal complet des 458 séances simulées.
- `trades_test.csv` : journal des 68 transactions exécutées par RF + GARCH.

## 12.6. Comparaison des performances financières sur Test

### 12.6.1. Résultats globaux

| Indicateur | RF + GARCH | Buy & Hold | Cash |
|---|---:|---:|---:|
| Nombre de séances | 458 | 458 | 458 |
| Capital initial (USD) | 100 000,00 | 100 000,00 | 100 000,00 |
| Capital final (USD) | 108 869,68 | 127 933,94 | 100 000,00 |
| Gain net (USD) | 8 869,68 | 27 933,94 | 0,00 |
| Rendement cumulé | 8,8697 % | 27,9339 % | 0 % |
| Rendement annualisé | 4,7869 % | 14,5158 % | 0 % |
| Volatilité annualisée | 5,5979 % | 20,7609 % | 0 % |
| Ratio de Sharpe | 0,8631 | 0,7564 | N/D |
| Drawdown maximal | -6,6845 % | -23,7509 % | 0 % |
| Pire rendement journalier | -1,5637 % | -6,4196 % | 0 % |
| Nombre de transactions | 68 | 1 | 0 |
| Coûts totaux (USD) | 3 979,11 | 99,90 | 0,00 |
| Turnover cumulé | 37,3754 | 0,9990 | 0 |
| Turnover moyen journalier | 8,1606 % | 0,2181 % | 0 % |
| Exposition moyenne | 8,3651 % | 99,9993 % | 0 % |

La stratégie RF + GARCH réalise un rendement net cumulé de 8,8697 %, correspondant à un bénéfice de 8 869,68 USD sur la période de Test.

La stratégie Buy & Hold conserve la meilleure rentabilité absolue avec un rendement cumulé de 27,9339 %.

Cependant, la stratégie RF + GARCH présente une volatilité annualisée plus faible et un drawdown maximal moins important. Son ratio de Sharpe atteint 0,8631, contre 0,7564 pour Buy & Hold, ce qui traduit une meilleure performance ajustée au risque sur la période étudiée.

Cette réduction du risque doit être interprétée en tenant compte de la faible exposition moyenne de la stratégie au marché, qui atteint seulement 8,3651 %.

Le ratio de Sharpe de la stratégie Cash reste indéfini en raison de sa volatilité nulle.

### 12.6.2. Analyse des pertes extrêmes

| Indicateur | RF + GARCH | Buy & Hold | Cash |
|---|---:|---:|---:|
| VaR 95 % | 0,4187 % | 1,9580 % | 0 % |
| ES 95 % | 0,8246 % | 2,7604 % | 0 % |
| VaR 99 % | 0,9666 % | 2,9943 % | 0 % |
| ES 99 % | 1,3710 % | 4,4469 % | 0 % |

Les mesures historiques de Value at Risk et d'Expected Shortfall sont calculées sur les pertes journalières nettes des portefeuilles.

Les résultats montrent que la stratégie RF + GARCH présente des pertes extrêmes inférieures à celles du Buy & Hold aux deux niveaux de confiance étudiés.

À un niveau de confiance de 99 %, l'Expected Shortfall atteint 1,3710 % pour RF + GARCH, contre 4,4469 % pour Buy & Hold.

**Fichier généré :** `performance_test.csv`.

## 12.7. Analyse des régimes de volatilité sur Test

### 12.7.1. Répartition des régimes

Conformément à l'expérience distinctive du binôme B02, nous avons étudié les performances de la stratégie pendant les périodes de faible et de forte volatilité.

La classification repose sur la volatilité historique d'IWM calculée sur 20 séances, avec un seuil fixé à partir de la médiane des données d'apprentissage.

| Régime | Condition | Séances | Proportion |
|---|---|---:|---:|
| Low | Volatilité inférieure ou égale au seuil | 319 | 69,65 % |
| High | Volatilité supérieure au seuil | 139 | 30,35 % |
| Total | | 458 | 100 % |

Le régime utilisé est celui connu à la date de décision. Le portefeuille reste continu lors des changements de régime afin de préserver la cohérence des positions et des transactions.

### 12.7.2. Performances de RF + GARCH par régime

| Indicateur | Low | High |
|---|---:|---:|
| Nombre de séances | 319 | 139 |
| Rendement cumulé | 2,3828 % | 6,3359 % |
| Volatilité annualisée | 4,1737 % | 7,9613 % |
| Ratio de Sharpe | 0,4664 | 1,4386 |
| Drawdown maximal | -3,0763 % | -4,7493 % |
| Pire rendement journalier | -1,3994 % | -1,5637 % |
| Gain net (USD) | 2 391,50 | 6 478,17 |
| Nombre de transactions | 32 | 36 |
| Coûts totaux (USD) | 2 277,80 | 1 701,31 |
| Turnover cumulé | 21,2856 | 16,0898 |
| Turnover moyen journalier | 6,6726 % | 11,5754 % |
| Exposition moyenne | 5,3186 % | 15,3567 % |
| VaR 95 % | 0,1676 % | 0,8366 % |
| ES 95 % | 0,5879 % | 1,1309 % |
| VaR 99 % | 0,8810 % | 1,4383 % |
| ES 99 % | 1,0749 % | 1,5285 % |

La stratégie réalise ses meilleures performances en période de forte volatilité, avec un rendement cumulé de 6,3359 % et un ratio de Sharpe de 1,4386.

En période de faible volatilité, la stratégie reste rentable avec un rendement cumulé de 2,3828 %.

Le régime High présente également une exposition moyenne et un turnover journalier plus élevés. Les performances observées doivent donc être interprétées en tenant compte du niveau d'investissement et de l'activité de trading.

### 12.7.3. Comparaison avec Buy & Hold par régime

| Indicateur | RF + GARCH Low | Buy & Hold Low | RF + GARCH High | Buy & Hold High |
|---|---:|---:|---:|---:|
| Rendement cumulé | 2,3828 % | 1,1464 % | 6,3359 % | 26,4839 % |
| Ratio de Sharpe | 0,4664 | 0,1415 | 1,4386 | 1,8514 |
| Drawdown maximal | -3,0763 % | -15,6338 % | -4,7493 % | -17,3443 % |

En régime Low, RF + GARCH présente un rendement cumulé et un ratio de Sharpe supérieurs à ceux du Buy & Hold.

En régime High, Buy & Hold réalise une rentabilité et un ratio de Sharpe supérieurs. La stratégie RF + GARCH limite toutefois davantage le drawdown maximal.

Ces résultats mettent en évidence un compromis entre la participation aux hausses du marché et la maîtrise des pertes.

**Fichier généré :** `regimes_test.csv`.

## 12.8. Analyse de sensibilité aux coûts de transaction sur Test

### 12.8.1. Scénarios étudiés

Afin d'évaluer la robustesse de la stratégie face à une dégradation des conditions d'exécution, nous avons reproduit l'expérience de doublement des coûts sur les données de Test.

| Paramètre | Coûts normaux | Coûts doublés |
|---|---:|---:|
| Frais de transaction | 0,05 % | 0,10 % |
| Glissement | 0,05 % | 0,10 % |
| Coût total par côté | 0,10 % | 0,20 % |
| Coût estimé aller-retour | 0,20 % | 0,40 % |
| Seuil d'achat | 0,20 % | 0,20 % |

Les prévisions, les règles de décision et les paramètres de dimensionnement sont conservés afin de mesurer uniquement l'effet de la modification des coûts d'exécution.

### 12.8.2. Résultats obtenus

| Régime RF + GARCH | Coûts normaux | Coûts doublés |
|---|---:|---:|
| Low | 2,3828 % | 0,2241 % |
| High | 6,3359 % | 4,6418 % |
| Global | 8,8697 % | 4,8763 % |

Le doublement des coûts entraîne une diminution du rendement cumulé global d'environ 3,9934 points de pourcentage.

La stratégie conserve une rentabilité positive dans les deux régimes de volatilité.

En régime High, le rendement cumulé reste relativement élevé avec 4,6418 %. En régime Low, il diminue fortement pour atteindre seulement 0,2241 %.

Ces résultats confirment la sensibilité de la stratégie aux coûts de transaction, notamment en raison de son turnover élevé.

**Fichiers générés :**

- `performance_test.csv`
- `regimes_test.csv`
- `journaux_scenarios_test.csv`

## 12.9. Décomposition des gains et des pertes sur Test

Afin de mieux comprendre l'origine des performances, nous avons décomposé les gains nets entre les variations nocturnes, les variations intrajournalières et les coûts de transaction.

| Composante (USD) | Global | Low | High |
|---|---:|---:|---:|
| Gains overnight | 3 559,59 | 1 575,95 | 1 983,64 |
| Gains intraday | 9 289,20 | 3 093,36 | 6 195,84 |
| Coûts déduits | -3 979,11 | -2 277,80 | -1 701,31 |
| Gain net | 8 869,68 | 2 391,50 | 6 478,17 |

Les montants sont arrondis après calcul.

Sur la période de Test, les gains intrajournaliers constituent la principale source de gains bruts de la stratégie.

En régime High, les gains intraday atteignent 6 195,84 USD, contre 1 983,64 USD pour les gains overnight.

Cette répartition diffère de celle observée sur la validation, où les gains du régime High provenaient principalement des variations nocturnes.

Cette évolution souligne la variabilité des sources de performance selon les périodes étudiées. La décomposition comptable ne suffit toutefois pas à démontrer l'existence d'un avantage prédictif intrajournalier du modèle Random Forest.

## 12.10. Comparaison entre Validation et Test

La comparaison entre les deux périodes permet d'étudier la stabilité et la capacité de généralisation de la stratégie retenue.

| Indicateur RF + GARCH | Validation | Test |
|---|---:|---:|
| Nombre de séances | 501 | 458 |
| Capital initial (USD) | 100 000,00 | 100 000,00 |
| Capital final (USD) | 103 873,11 | 108 869,68 |
| Gain net (USD) | 3 873,11 | 8 869,68 |
| Rendement cumulé | 3,8731 % | 8,8697 % |
| Rendement annualisé | 1,9298 % | 4,7869 % |
| Volatilité annualisée | 3,1059 % | 5,5979 % |
| Ratio de Sharpe | 0,6309 | 0,8631 |
| Drawdown maximal | -5,0367 % | -6,6845 % |
| Nombre de transactions | 49 | 68 |
| Coûts totaux (USD) | 2 862,62 | 3 979,11 |
| Turnover cumulé | 28,2373 | 37,3754 |
| Turnover moyen journalier | 5,6362 % | 8,1606 % |
| Exposition moyenne | 5,5856 % | 8,3651 % |
| Rendement en régime Low | -0,2983 % | 2,3828 % |
| Rendement en régime High | 4,1839 % | 6,3359 % |
| Rendement à coûts doublés | 0,9778 % | 4,8763 % |

Les résultats montrent une amélioration du rendement annualisé et du ratio de Sharpe sur la période de Test.

La stratégie conserve également une rentabilité positive en période de forte volatilité et lorsque les coûts de transaction sont doublés.

Cette amélioration s'accompagne toutefois d'une augmentation de la volatilité, du drawdown maximal, de l'exposition moyenne et du turnover.

Les deux périodes ayant des durées et des conditions de marché différentes, les indicateurs annualisés complètent la comparaison des rendements cumulés.

**Fichier généré :** `comparaison_validation_test.csv`.

## 12.11. Implémentation et reproductibilité

L'évaluation finale est réalisée à l'aide d'un script indépendant qui réutilise les modèles gelés et le moteur de backtesting existant.

**Script principal :** `src/d06_test_final.py`.

### Commandes d'exécution

Depuis la racine du projet, dans l'environnement virtuel `.venv-d08`, les commandes suivantes ont été utilisées.

**Vérification de la reproductibilité sur Validation**

    python -m src.d06_test_final --check

**Exécution du backtesting final sur Test**

    python -m src.d06_test_final --test

Le script protège les résultats existants contre tout écrasement. Une nouvelle exécution complète nécessite un répertoire de sortie disponible.

### Organisation des résultats

Les résultats de l'évaluation finale sont enregistrés dans le répertoire `reports/backtest_test/`, indépendamment des résultats de validation et du Paper Trading.

| Fichier | Description |
|---|---|
| `backtest_test.csv` | Données préparées et prévisions synchronisées |
| `journal_test.csv` | Journal complet des 458 séances |
| `trades_test.csv` | Journal des 68 transactions exécutées |
| `performance_test.csv` | Performances globales des stratégies selon les coûts |
| `regimes_test.csv` | Performances selon les régimes de volatilité |
| `annees_test.csv` | Performances annuelles |
| `journaux_scenarios_test.csv` | Journaux des stratégies et des scénarios de coûts |
| `comparaison_validation_test.csv` | Comparaison entre Validation et Test |
| `protocole.json` | Métadonnées du protocole expérimental |
| `resume_test.md` | Synthèse des résultats de l'évaluation finale |

# 13. Conclusion générale du livrable D06

Ce livrable a permis de transformer les prévisions de rendement et de volatilité issues des travaux précédents en une stratégie de trading dynamique combinant Random Forest et GARCH(1,1).

Le moteur de backtesting développé intègre les contraintes d'exécution, les coûts de transaction, le glissement, la gestion des liquidités, le dimensionnement dynamique des positions et le respect de la chronologie des informations disponibles.

Sur la période de validation, la stratégie réalise un rendement net cumulé de 3,8731 %, avec un ratio de Sharpe de 0,6309 et un drawdown maximal de -5,0367 %.

L'évaluation finale sur les données de Test confirme une rentabilité positive hors échantillon, avec un rendement cumulé de 8,8697 %, un ratio de Sharpe de 0,8631 et un drawdown maximal de -6,6845 %.

La stratégie Buy & Hold conserve une rentabilité absolue supérieure sur les deux périodes. RF + GARCH présente toutefois une volatilité et un drawdown maximal plus faibles, ainsi qu'un meilleur ratio de Sharpe sur Test.

## 13.1. Réponse à la problématique B02

**Une prévision de rendement exploitable survit-elle aux épisodes de turbulence des petites capitalisations américaines ?**

Les résultats obtenus apportent une réponse favorable, mais nuancée, concernant la rentabilité de la stratégie étudiée.

En période de forte volatilité, RF + GARCH réalise un rendement cumulé de 4,1839 % sur la validation et de 6,3359 % sur le Test.

Même lorsque les coûts de transaction sont doublés, la stratégie conserve un rendement positif en régime High, avec 3,1794 % sur la validation et 4,6418 % sur le Test.

Ces résultats montrent que la stratégie conserve une rentabilité positive pendant les épisodes de turbulence observés.

Cependant, la contribution des variations nocturnes, les différences d'exposition au marché et la variation des sources de gains entre les deux périodes ne permettent pas d'attribuer l'ensemble des performances à la seule qualité prédictive de Random Forest.




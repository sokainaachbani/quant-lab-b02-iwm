# D05 — Machine Learning & Deep Learning
## Prévision du rendement journalier de l’ETF IWM

**Projet :** QUANT LAB — Trading Intelligent — Variante B02  
**Actif étudié :** IWM (iShares Russell 2000 ETF)  
**Benchmark :** SPY  
**Période des données :** 2018–2026  
**Optimisation :** Train 2018–2022  
**Comparaison des modèles :** Validation 2023–2024  
**Test 2025–2026 :** non chargé et non utilisé ; réservé à l’évaluation finale.

---

## 1. Objectif du travail

Cette étape D05 vise à comparer onze modèles de prévision du rendement journalier de l’ETF IWM, puis à optimiser les hyperparamètres de dix d’entre eux avec Optuna.

La question générale du projet est la suivante :

> **Une prévision de rendement exploitable survit-elle aux épisodes de turbulence des petites capitalisations ?**

D05 constitue une première étape : elle mesure la qualité prédictive des modèles sur la période de validation. La rentabilité réelle d’une stratégie, après frais et slippage, sera étudiée séparément dans D06.

## 2. Données et variables

La cible est le rendement simple de IWM à la séance suivante, noté `Target` :

- décision prise après la clôture de la séance \(t\) ;
- prévision du rendement de IWM à la séance \(t+1\) ;
- trente variables explicatives, toutes disponibles à la clôture de \(t\).

Les variables regroupent :

- rendements courants de IWM et SPY ;
- rendements retardés de 1, 2, 3, 5 et 10 séances ;
- moyennes mobiles sur 5, 10 et 20 séances ;
- volatilités glissantes sur 5, 10 et 20 séances ;
- momentum sur 5, 10 et 20 séances.

### Découpage temporel

| Jeu | Période des observations | Nombre d’observations | Utilisation |
|---|---|---:|---|
| Train | 2018–2022 | 1 237 | Entraînement et optimisation |
| Validation | 2023–2024 | 501 | Comparaison finale des modèles |
| Test | 2025–2026 | 458 | Réservé à l’évaluation finale ; non utilisé dans D05 |

Le découpage respecte l’ordre chronologique. Les variables explicatives sont construites à partir d’informations disponibles à la date de décision. La normalisation est ajustée sur les données d’apprentissage, et non sur la Validation.

## 3. Les onze modèles comparés

| Famille | Modèles |
|---|---|
| Modèles linéaires | OLS, Ridge, Lasso, Elastic Net |
| Machine Learning | Decision Tree, Random Forest, Gradient Boosting, XGBoost |
| Deep Learning | MLP, LSTM, GRU |

Les modèles classiques utilisent les trente variables tabulaires. Le LSTM et le GRU exploitent également des séquences temporelles de plusieurs séances.

### Architecture des réseaux

- **MLP :** réseau dense à deux couches cachées dans la configuration optimisée (64 puis 32 neurones).
- **LSTM :** deux couches récurrentes, 32 unités cachées et séquences de 20 séances.
- **GRU :** deux couches récurrentes, 32 unités cachées et séquences de 30 séances.

Les réseaux sont implémentés avec PyTorch. L’apprentissage utilise Adam et une fonction de perte MSE. Un mécanisme d’early stopping limite l’entraînement et restaure le meilleur checkpoint.

## 4. Méthodologie d’optimisation

Dix modèles ont été optimisés avec **Optuna** ; OLS n’a pas d’hyperparamètre à optimiser.

| Élément | Protocole |
|---|---|
| Nombre d’essais | 30 par modèle, soit 300 essais |
| Échantillonneur | TPE, avec graine 42 |
| Validation interne | TimeSeriesSplit, 5 folds |
| Données utilisées pour l’optimisation | Train uniquement |
| Fonction objectif | Minimisation de la MAE moyenne des 5 folds |
| Réentraînement final | Sur l’ensemble du Train |
| Évaluation comparative | Validation, 501 observations |

Le TPE utilise les résultats des essais précédents pour orienter les essais suivants vers les configurations prometteuses. Les données de Validation ne servent pas à choisir les hyperparamètres.

### Bilan des essais Optuna

| Statut | Nombre |
|---|---:|
| COMPLETE | 250 |
| PRUNED | 50 |
| FAIL | 0 |
| **Total** | **300** |

![Historique d’optimisation Optuna](../../results/optimization/figures/optimization_history.png)

*Figure 1 — Historique des essais Optuna. Le graphique permet de suivre l’évolution de la meilleure valeur de la fonction objectif au fil des essais.*

![Importance des hyperparamètres](../../results/optimization/figures/param_importances.png)

*Figure 2 — Importance des hyperparamètres estimée par fANOVA. Les paramètres de régularisation jouent un rôle majeur dans plusieurs modèles.*

## 5. Résultats sur la Validation

Les modèles optimisés sont comparés sur les mêmes 501 dates de Validation.

### Classement des modèles

| Rang | Modèle | MAE | RMSE | DA | R² |
|---:|---|---:|---:|---:|---:|
| 1 | Random Forest | **0.009933** | **0.012802** | 53.09 % | 0.0041 |
| 2 | LSTM | 0.009953 | 0.012825 | 53.09 % | 0.0006 |
| 3 | GRU | 0.009987 | 0.012849 | 49.70 % | -0.0032 |
| 4 | Elastic Net | 0.009989 | 0.012835 | 52.30 % | -0.0010 |
| 5 | Historical Mean | 0.009989 | 0.012835 | 52.30 % | -0.0010 |
| 6 | Lasso | 0.009989 | 0.012835 | 52.30 % | -0.0011 |
| 7 | Gradient Boosting | 0.009990 | 0.012859 | **53.49 %** | -0.0047 |
| 8 | Ridge | 0.009990 | 0.012837 | 51.50 % | -0.0013 |
| 9 | Zero Return | 0.009995 | 0.012840 | — | -0.0018 |
| 10 | XGBoost | 0.010007 | 0.012871 | 52.69 % | -0.0067 |
| 11 | MLP | 0.010024 | 0.012910 | 50.90 % | -0.0127 |
| 12 | Decision Tree | 0.010108 | 0.013045 | 52.89 % | -0.0341 |
| 13 | OLS | 0.010434 | 0.013395 | 47.70 % | -0.0902 |

**Lecture du tableau :** le Random Forest obtient la meilleure MAE et le meilleur RMSE. Le Gradient Boosting obtient la meilleure Directional Accuracy. Toutefois, les écarts entre les meilleurs modèles et la moyenne historique restent faibles.

![Classement selon la MAE](../../results/ml/comparison/figures/01_mae_ranking.png)

*Figure 3 — Classement des modèles selon la MAE. Une valeur plus faible indique une erreur absolue moyenne plus faible.*

![Comparaison des RMSE](../../results/ml/comparison/figures/02_rmse_comparison.png)

*Figure 4 — Comparaison des modèles selon la racine de l’erreur quadratique moyenne.*

![Directional Accuracy](../../results/ml/comparison/figures/03_directional_accuracy.png)

*Figure 5 — Directional Accuracy : proportion de séances pour lesquelles le signe prévu correspond au signe observé.*

## 6. L’optimisation a-t-elle amélioré les modèles ?

Par rapport aux configurations par défaut, l’optimisation améliore la MAE de Validation pour huit des dix modèles optimisables. Le gain le plus important concerne le Decision Tree.

| Modèle | Gain de MAE par rapport au défaut |
|---|---:|
| Decision Tree | +30.91 % |
| XGBoost | +8.04 % |
| Gradient Boosting | +0.91 % |
| Random Forest | +3.37 % |
| Ridge | +4.20 % |
| LSTM | +0.35 % |
| GRU | +0.21 % |
| MLP | +0.12 % |
| Elastic Net | +0.00 % |
| Lasso | -0.003 % |

Le gain provient principalement d’une régularisation plus forte, qui réduit le surapprentissage et rapproche plusieurs prévisions de la moyenne historique.

![MAE initiale et optimisée](../../results/ml/comparison/figures/04_mae_initial_vs_optimized.png)

*Figure 6 — Comparaison des performances avant et après optimisation.*

## 7. Les différences sont-elles statistiquement significatives ?

Le test de **Diebold-Mariano**, avec correction de Harvey-Leybourne-Newbold, compare les pertes de chaque modèle à celles de la moyenne historique.

| Modèle optimisé | DM sur erreur absolue | p-value |
|---|---:|---:|
| Random Forest | -1.489 | 0.137 |
| LSTM | -1.187 | 0.236 |
| GRU | -0.047 | 0.963 |
| Gradient Boosting | +0.037 | 0.970 |
| Lasso | +0.227 | 0.820 |
| XGBoost | +0.477 | 0.634 |
| Ridge | +0.525 | 0.600 |
| MLP | +0.630 | 0.529 |
| Decision Tree | +1.202 | 0.230 |
| OLS | +3.230 | **0.001** |

Au seuil de 5 %, aucun modèle optimisé ne surpasse significativement la moyenne historique. Le Random Forest présente une meilleure erreur en valeur observée, mais sa p-value de 0.137 ne permet pas de conclure à une différence statistiquement significative. OLS est significativement moins performant.

## 8. Analyse selon le régime de volatilité

Une séance est classée en forte volatilité lorsque `IWM_Vol_20` dépasse la médiane calculée sur Train, soit **0.013513**.

La Validation comprend 178 séances de forte volatilité et 323 séances de faible volatilité.

| Modèle | MAE faible volatilité | MAE forte volatilité |
|---|---:|---:|
| Random Forest | 0.009710 | 0.010337 |
| LSTM | 0.009732 | 0.010353 |
| Gradient Boosting | 0.009758 | 0.010411 |
| GRU | 0.009747 | 0.010423 |
| Historical Mean | 0.009743 | 0.010436 |

La MAE augmente en période de forte volatilité pour tous les modèles présentés. Cela indique que les épisodes de plus grande amplitude rendent la prévision plus difficile. Les différences observées doivent toutefois être interprétées avec prudence, compte tenu du nombre limité d’observations par régime.

## 9. Limites et points de vigilance

1. **Signal prédictif faible :** les écarts de MAE entre les modèles sont très réduits.
2. **Absence de supériorité statistique :** aucun modèle optimisé ne bat significativement la moyenne historique au seuil de 5 %.
3. **Prévisions proches de la moyenne :** plusieurs modèles fortement régularisés produisent des prévisions quasi constantes.
4. **Réseaux peu entraînés :** les nombres d’époques finaux sont faibles — 1 pour le MLP, 2 pour le LSTM et 8 pour le GRU.
5. **Turnover :** le nombre de changements de position est un indicateur approximatif ; il ne représente pas directement le turnover financier réel.
6. **Sélection parmi plusieurs modèles :** le classement sur Validation peut lui-même introduire un biais de sélection. Le Test doit être utilisé une seule fois, à l’étape finale.

### Pourquoi la meilleure MAE ne signifie pas nécessairement la meilleure stratégie

Le Random Forest arrive en tête en MAE, mais il présente 197 changements de position. Le LSTM n’en présente que 16, mais reste Long environ 96 % du temps. Le Gradient Boosting atteint la meilleure DA, avec 170 changements.

Ces éléments ne suffisent pas à déterminer la meilleure stratégie. Il faut tenir compte des frais, du slippage, du rendement net, du drawdown et du turnover réel.

![Temps d’entraînement des modèles](../../results/ml/comparison/figures/05_training_time.png)

*Figure 7 — Temps d’entraînement des modèles. Les durées sont mesurées sur CPU et peuvent varier d’une exécution à l’autre.*

## 10. Conclusion

Le benchmark D05 a comparé onze modèles et optimisé dix d’entre eux à l’aide de 300 essais Optuna, en utilisant uniquement les données Train pour l’optimisation.

Le Random Forest optimisé obtient la meilleure MAE sur la Validation (**0.009933**), suivi du LSTM (**0.009953**). Le Gradient Boosting obtient la meilleure Directional Accuracy (**53.49 %**).

Cependant, aucun modèle optimisé ne surpasse significativement la moyenne historique selon le test de Diebold-Mariano au seuil de 5 %. Les gains obtenus par optimisation s’expliquent principalement par une régularisation plus forte.

**Conclusion principale :** les modèles améliorent parfois les scores par rapport à leurs configurations par défaut, mais les résultats de D05 ne démontrent pas encore l’existence d’un avantage prédictif suffisamment robuste pour être exploité en trading.

La suite du projet, D06, devra évaluer les stratégies Long/Cash sur les modèles gelés, en intégrant les frais et le slippage, puis examiner le rendement net, le drawdown, le Sharpe et le turnover réel. Le Test 2025–2026 restera réservé à l’évaluation finale.

---

## Annexe — Repères méthodologiques

- **MAE :** erreur absolue moyenne ; plus elle est faible, mieux c’est.
- **RMSE :** racine de l’erreur quadratique moyenne ; pénalise davantage les grandes erreurs.
- **DA :** proportion de prévisions dont le signe correspond au signe réel.
- **R² :** mesure la part de variance expliquée par le modèle ; une valeur négative indique une performance inférieure à la prévision de la moyenne de référence selon cette métrique.
- **Diebold-Mariano :** test statistique comparant les pertes prédictives de deux modèles.
- **Optuna / TPE :** outils de recherche d’hyperparamètres ; TPE exploite les résultats précédents pour orienter les essais.
- **LSTM / GRU :** réseaux récurrents conçus pour exploiter des séquences temporelles.

*Les figures sont référencées par des chemins relatifs à la racine du dépôt QUANT LAB. Pour les afficher, conserver le fichier Markdown à la racine du dépôt, ou adapter les chemins si le fichier est déplacé.*

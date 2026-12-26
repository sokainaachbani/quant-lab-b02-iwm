## Livrable 4 : Développement et évaluation du module de risque
## 1. Objectif du livrable
Développer un module de gestion du risque basé sur les modèles ARIMA-GARCH afin de prévoir la volatilité des rendements de l'ETF IWM et de quantifier les pertes potentielles à l'aide de la VaR et de l'Expected Shortfall (ES). Évaluer la fiabilité de ces estimations à travers des tests statistiques et le backtesting
## 2. Détection des effets ARCH-LM
Avant l'estimation du modèle GARCH, un test ARCH-LM a été appliqué aux résidus des modèles ARIMA , SARIMA et SARIMAX.

Cette étape permet de vérifier si les erreurs des modèles présentent une hétéroscédasticité conditionnelle, c'est-à-dire une variance qui évolue dans le temps.

Le test a été réalisé sur les données d'entraînement couvrant la période 2018–2022, avec 10 retards.
Les résultats obtenus sont :
| Modèle | Statistique ARCH-LM | p-value | Conclusion |
|:---|---:|---:|:---|
| ARIMA | 414.73 | 6.87 × 10⁻8³ | Effets ARCH détectés |
| SARIMA | 370,1627 | 2,08 × 10⁻⁷³ | Effets ARCH détectés |
| SARIMAX | 321,8749 | 3,66 × 10⁻⁶³ | Effets ARCH détectés |

Les deux p-values sont largement inférieures au seuil de signification de 5 %. L'hypothèse d'absence d'effets ARCH est donc rejetée.

Ces résultats justifient l'utilisation d'un modèle GARCH pour modéliser la volatilité conditionnelle des résidus.

## 3. Estimation du modèle GARCH(1,1)
À la suite de la détection des effets ARCH sur les résidus des modèles de moyenne, un modèle GARCH(1,1) a été estimé sur les résidus du modèle ARIMA(0,0,1).

L'estimation a été réalisée sur les 1 257 observations de l'ensemble d'entraînement (2018–2022).

Le modèle utilise une distribution de Student-t standardisée afin de prendre en compte la possibilité de rendements présentant des queues épaisses.
Les paramètres estimés sont :
| Paramètre | Valeur estimée |
|:---|---:|
| Omega (ω) | 0,0294 |
| Alpha (α) | 0,1328 |
| Beta (β) | 0,8648 |
| Nu (ν) | 9,3679 |
| Alpha + Beta | 0,9976 |

La somme α + β est proche de 1, ce qui indique une forte persistance de la volatilité. Ainsi, les chocs sur les rendements peuvent avoir un effet durable sur la volatilité conditionnelle estimée.

Le modèle ARIMA(0,0,1) permet d'estimer la moyenne conditionnelle des rendements, tandis que le modèle GARCH(1,1) estime leur variance conditionnelle.
## 4. Diagnostic du modèle GARCH
Après l'estimation, plusieurs tests statistiques ont été appliqués aux résidus standardisés afin de vérifier si le modèle explique correctement les principales dépendances temporelles.

Les résultats obtenus sont :
| Test statistique | Statistique | p-value |
|:---|---:|---:|
| Ljung-Box sur les résidus standardisés | 9.5264 | 0.4829 |
| Ljung-Box sur les résidus standardisés au carré | 7.1008 | 0.7158 |
| ARCH-LM sur les résidus standardisés | 7.4120 | 0.6860 |
| Jarque-Bera | 93,4582	 | 5,079 × 10⁻²¹ |

Les tests Ljung-Box et ARCH-LM montrent que le modèle ARIMA-GARCH(1,1) capture correctement l'autocorrélation et les effets ARCH étudiés dans les résidus standardisés. Cependant, le test de Jarque-Bera montre que ces résidus ne suivent pas une loi normale. L'utilisation d'une distribution de Student-t dans le modèle GARCH est donc pertinente pour mieux prendre en compte les queues épaisses des rendements.
## 5. Prévision de la volatilité
Une prévision de volatilité à un pas de temps (one-step-ahead forecasting) a été réalisée sur l'ensemble de validation couvrant la période 2023–2024, soit 502 observations.

La procédure utilise les paramètres estimés sur l'ensemble d'entraînement (2018–2022), sans les réestimer pendant la validation. Les prévisions sont actualisées progressivement à partir des observations réelles déjà disponibles.

Pour chaque date, le modèle ARIMA-GARCH(1,1) calcule :
- Le rendement prévu par ARIMA(0,0,1) ;
- Le résidu observé, calculé à partir de la différence entre le rendement réel et le rendement prévu ;
- La variance conditionnelle prévue par GARCH(1,1) ;
- La volatilité conditionnelle correspondante, obtenue à partir de la racine carrée de la variance prévue.
Les observations réelles de chaque journée sont utilisées uniquement pour actualiser les prévisions de la journée suivante, afin d'éviter toute fuite de données.

## 6. Évaluation des prévisions de volatilité
Les prévisions de volatilité du modèle ARIMA-GARCH(1,1) ont été évaluées à l'aide de plusieurs indicateurs calculés sur les 502 observations de l'ensemble de validation (2023–2024).

Les résultats obtenus sont :
| Indicateur | Valeur |
|:---|---:|
| Nombre d'observations | 502 |
| MAE | 0,007254 |
| RMSE | 0,009058 |
| Corrélation | 0,103589 |

La comparaison utilise une proxy de volatilité observée, construite à partir de la valeur absolue des résidus ARIMA sur une journée. Il ne s'agit donc pas d'une mesure de volatilité réalisée calculée à partir de données intrajournalières.

La corrélation obtenue (0,103589), relativement faible et positive, indique que le modèle reproduit encore difficilement les variations quotidiennes de cette proxy.

Les valeurs du MAE et du RMSE mesurent l'écart entre la volatilité prévue et la proxy observée. Le QLIKE constitue un indicateur complémentaire d'évaluation des prévisions de variance.
## 7. Calcul de la Value at Risk et de l'Expected Shortfall

Deux niveaux de confiance ont été considérés : 95 % et 99 %.

Les deux mesures de risque utilisées sont :

Value at Risk (VaR) : seuil de perte qui ne devrait être dépassé que dans une proportion donnée des cas, selon le niveau de confiance choisi.

Expected Shortfall (ES) : perte moyenne estimée lorsque la perte dépasse le seuil de VaR.

Les calculs ont été effectués pour un portefeuille de référence de 100 000 USD, supposé entièrement investi dans IWM.

À titre d'exemple, les estimations obtenues pour la première journée de validation, le 03/01/2023, sont les suivantes :
| Mesure de risque | Perte estimée le 03/01/2023 |
|:---|---:|
| VaR 95 % | 2 320,04 USD |
| ES 95 % | 3 104,69 USD |
| VaR 99 % | 3 570,24 USD |
| ES 99 % | 4 371,08 USD |

Ces résultats montrent que les pertes potentielles estimées sont plus importantes au niveau de confiance de 99 % qu'à celui de 95 %. De plus, l'Expected Shortfall est supérieur à la VaR correspondante, car il représente la perte moyenne estimée dans les scénarios où le seuil de VaR est dépassé.

Ces valeurs sont des estimations conditionnelles du risque sur une journée et non des pertes réellement observées.

## 8. Backtesting de la Value at Risk
Un backtesting a été réalisé sur les données de validation afin de comparer les pertes réellement observées aux seuils de VaR estimés par le modèle ARIMA-GARCH(1,1).

Une violation est comptabilisée lorsque la perte réelle dépasse strictement la VaR prévue.

Les résultats obtenus sur 502 observations sont les suivants :
| Niveau de confiance | Violations attendues | Violations observées | Taux observé | Statistique LR (Kupiec POF) | p-value (Kupiec) | Conclusion |
|:---|---:|---:|---:|---:|---:|:---|
| VaR 95 % | 25,10 | 22 | 4,38 % | 0,4198 | 0,5170 | PASS (couverture valide) |
| VaR 99 % | 5,02 | 6 | 1,20 % | 0,1819 | 0,6698 | PASS (couverture valide) |

Pour la VaR 95 %, le taux de violations observé est de 4,38 %, contre 5 % théoriquement attendus. Le test de proportion des échecs de Kupiec (POF) donne une statistique $LR = 0,4198$ ($p\text{-value} = 0,5170 \ge 0,05$), ce qui ne permet pas de rejeter l'hypothèse nulle de couverture correcte.

Pour la VaR 99 %, le taux observé est de 1,20 %, contre 1 % théoriquement attendu, avec $LR = 0,1819$ ($p\text{-value} = 0,6698 \ge 0,05$).

Le test de Kupiec valide donc statistiquement les estimations de VaR 95 % et VaR 99 % produites par le modèle SARIMA-GARCH(1,1) avec distribution Student-t sur la période de validation.
Pour la VaR à 95 %, le taux de violations observé est de 4,98 %, contre 5 % théoriquement attendus. Les deux valeurs sont très proches.

Pour la VaR à 99 %, le taux observé est de 1,20 %, contre 1 % théoriquement attendu. Le nombre de violations est légèrement supérieur à celui attendu.

> **Note méthodologique :** Bien que le modèle `ARIMA(0,0,1)` ait été retenu en D03 pour la prévision pure de la moyenne, le module D04 utilise `SARIMA(1,0,1)x(1,0,1,5)` comme filtre de moyenne afin d'extraire des résidus tenant compte de la structure hebdomadaire avant la modélisation de la variance conditionnelle par GARCH(1,1).

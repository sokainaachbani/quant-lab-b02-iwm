# Livrable 4 : Développement et évaluation du module de risque
## 1. Objectif du livrable

Développer un module de gestion du risque basé sur les modèles SARIMA-GARCH afin de prévoir la volatilité des rendements de l'ETF IWM et de quantifier les pertes potentielles à l'aide de la VaR et de l'Expected Shortfall (ES). Évaluer la fiabilité de ces estimations à travers des tests statistiques et le backtesting

## 2. Détection des effets ARCH-LM

Avant l'estimation du modèle GARCH, un test ARCH-LM a été appliqué aux résidus des modèles SARIMA et SARIMAX.

Cette étape permet de vérifier si les erreurs des modèles présentent une hétéroscédasticité conditionnelle, c'est-à-dire une variance qui évolue dans le temps.

Le test a été réalisé sur les données d'entraînement couvrant la période 2018–2022, avec 10 retards.
Les résultats obtenus sont :
| Modèle | Statistique ARCH-LM | p-value | Conclusion |
|:---|---:|---:|:---|
| SARIMA | 370,1627 | 2,08 × 10⁻⁷³ | Effets ARCH détectés |
| SARIMAX | 321,8749 | 3,66 × 10⁻⁶³ | Effets ARCH détectés |

Les deux p-values sont largement inférieures au seuil de signification de 5 %. L'hypothèse d'absence d'effets ARCH est donc rejetée.

Ces résultats justifient l'utilisation d'un modèle GARCH pour modéliser la volatilité conditionnelle des résidus.

## 3. Estimation du modèle GARCH(1,1)

À la suite de la détection des effets ARCH, un modèle GARCH(1,1) a été estimé sur les résidus du modèle SARIMA.

L'estimation a été réalisée sur les 1 257 observations de l'ensemble d'entraînement (2018–2022).

Le modèle utilise une distribution de Student-t afin de prendre en compte la possibilité de rendements présentant des queues épaisses.
Les paramètres estimés sont :
| Paramètre | Valeur estimée |
|:---|---:|
| Omega (ω) | 0,0303 |
| Alpha (α) | 0,1375 |
| Beta (β) | 0,8604 |
| Alpha + Beta | 0,9979 |

La somme α + β est proche de 1, ce qui indique une forte persistance de la volatilité. Ainsi, les chocs sur les rendements peuvent avoir un effet durable sur la volatilité conditionnelle estimée.

Le modèle SARIMA permet d'estimer la moyenne conditionnelle des rendements, tandis que le modèle GARCH estime leur variance conditionnelle.
## 4. Diagnostic du modèle GARCH

Après l'estimation, plusieurs tests statistiques ont été appliqués aux résidus standardisés afin de vérifier si le modèle explique correctement les principales dépendances temporelles.

Les résultats obtenus sont :
| Test statistique | Statistique | p-value |
|:---|---:|---:|
| Ljung-Box sur les résidus standardisés | 11,7334 | 0,3033 |
| Ljung-Box sur les résidus standardisés au carré | 5,7783 | 0,8335 |
| ARCH-LM sur les résidus standardisés | 6,1838 | 0,7996 |
| Jarque-Bera | 90,5103 | 2,22 × 10⁻²⁰ |

Les résultats des tests:
Ljung-Box : p-value supérieure à 0,05. Aucune autocorrélation significative détectée dans les résidus.

Ljung-Box sur résidus² : p-value supérieure à 0,05. Aucune dépendance significative détectée dans les résidus au carré.

ARCH-LM : p-value supérieure à 0,05. Aucun effet ARCH significatif restant n'est détecté. C'est un résultat favorable pour le modèle GARCH.

Jarque-Bera : p-value très inférieure à 0,05. Les résidus standardisés ne suivent pas une distribution normale.
## 5. Prévision de la volatilité

Une prévision de volatilité à un pas de temps a été réalisée sur l'ensemble de validation couvrant 2023–2024, soit 502 observations.

La procédure utilise les paramètres estimés sur l'ensemble d'entraînement. Les prévisions sont actualisées progressivement à partir des observations passées disponibles.

Pour chaque date, le modèle calcule :

Le rendement prévu par SARIMA ;

Le rendement résiduel observé ;

La variance conditionnelle prévue par GARCH ;

La volatilité conditionnelle correspondante.

## 6. Évaluation des prévisions de volatilité

Les prévisions de volatilité ont été évaluées à l'aide de plusieurs indicateurs calculés sur les 502 observations de validation.
Les résultats obtenus sont :
| Indicateur | Valeur |
|:---|---:|
| Nombre d'observations | 502 |
| MAE | 0,007267 |
| RMSE | 0,009076 |
| Corrélation | 0,115389 |

La comparaison utilise une proxy de volatilité construite à partir de la valeur absolue des résidus observés sur une journée. Il ne s'agit donc pas d'une mesure de volatilité réalisée calculée à partir de données intrajournalières.

La corrélation obtenue, relativement faible, indique que le modèle reproduit encore difficilement les variations quotidiennes de cette proxy.

Ces indicateurs constituent une première évaluation quantitative des prévisions de volatilité.
## 7. Calcul de la Value at Risk et de l'Expected Shortfall

Deux niveaux de confiance ont été considérés : 95 % et 99 %.

Les deux mesures de risque utilisées sont :

Value at Risk (VaR) : seuil de perte qui ne devrait être dépassé que dans une proportion donnée des cas, selon le niveau de confiance choisi.

Expected Shortfall (ES) : perte moyenne estimée lorsque la perte dépasse le seuil de VaR.

Les calculs ont été effectués pour un portefeuille de référence de 100 000 USD, supposé entièrement investi dans IWM.

À titre d'exemple, les estimations obtenues pour la première journée de validation, le 03/01/2023, sont les suivantes :
| Mesure de risque | Perte estimée le 03/01/2023 |
|:---|---:|
| VaR 95 % | 2 190,92 USD |
| ES 95 % | 2 973,36 USD |
| VaR 99 % | 3 438,18 USD |
| ES 99 % | 4 233,88 USD |

Ces résultats montrent que les pertes potentielles estimées sont plus importantes au niveau de confiance de 99 % qu'à celui de 95 %. De plus, l'Expected Shortfall est supérieur à la VaR correspondante, car il représente la perte moyenne estimée dans les scénarios où le seuil de VaR est dépassé.

Ces valeurs sont des estimations conditionnelles du risque sur une journée et non des pertes réellement observées.

## 8. Backtesting de la Value at Risk

Un backtesting a été réalisé sur les données de validation afin de comparer les pertes réellement observées aux seuils de VaR estimés.
Une violation est comptabilisée lorsque la perte observée dépasse la VaR prévue.

Les résultats obtenus sur 502 observations sont :
| Niveau de confiance | Violations attendues | Violations observées | Taux observé | Statistique LR (Kupiec POF) | p-value (Kupiec) | Conclusion |
|:---|---:|---:|---:|---:|---:|:---|
| VaR 95 % | 25,10 | 22 | 4,38 % | 0,4198 | 0,5170 | PASS (couverture valide) |
| VaR 99 % | 5,02 | 6 | 1,20 % | 0,1819 | 0,6698 | PASS (couverture valide) |

Pour la VaR 95 %, le taux de violations observé est de 4,38 %, contre 5 % théoriquement attendus. Le test de proportion des échecs de Kupiec (POF) donne une statistique $LR = 0,4198$ ($p\text{-value} = 0,5170 \ge 0,05$), ce qui ne permet pas de rejeter l'hypothèse nulle de couverture correcte.

Pour la VaR 99 %, le taux observé est de 1,20 %, contre 1 % théoriquement attendu, avec $LR = 0,1819$ ($p\text{-value} = 0,6698 \ge 0,05$).

Le test de Kupiec valide donc statistiquement les estimations de VaR 95 % et VaR 99 % produites par le modèle SARIMA-GARCH(1,1) avec distribution Student-t sur la période de validation.

> **Note méthodologique :** Bien que le modèle `ARIMA(0,0,1)` ait été retenu en D03 pour la prévision pure de la moyenne, le module D04 utilise `SARIMA(1,0,1)x(1,0,1,5)` comme filtre de moyenne afin d'extraire des résidus tenant compte de la structure hebdomadaire avant la modélisation de la variance conditionnelle par GARCH(1,1).

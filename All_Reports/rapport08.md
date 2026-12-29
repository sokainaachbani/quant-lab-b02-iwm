# D08 — Paper Trading
## B02 · IWM — Petites capitalisations américaines
## 1. Objectif

L'objectif de ce livrable est d'évaluer la stratégie Random Forest + GARCH(1,1)
dans des conditions de marché réelles, avec un portefeuille entièrement fictif.

L'expérience repose sur au moins cinq nouvelles séances boursières observées
après le gel de la stratégie, sans modification des règles de décision du D06.

## 2. Gel de la stratégie

La stratégie a été gelée avant le début du Paper Trading afin de garantir
la reproductibilité de l'expérience et d'éviter toute optimisation rétrospective.

| Paramètre | Valeur |
|---|---|
| Version | B02-D08-v1 |
| Date du gel (UTC) | 27/12/2026 à 14:10:32 |
| Actif principal | IWM |
| Actif de référence | SPY |
| Modèle de rendement | Random Forest |
| Modèle de volatilité | GARCH(1,1) |
| Nombre de variables | 30 |
| Capital initial | 100 000 USD fictifs |
| Frais de transaction | 0,05 % par côté |
| Glissement | 0,05 % par côté |
| Seuil d'achat | 0,20 % |
| Volatilité cible annuelle | 15 % |
| Bande de renforcement | 5 % |
| Exposition autorisée | 0 à 100 % |
| Vente à découvert | Interdite |
| Mode | Paper Only |

La configuration est conservée dans
[`configs/paper_trading.json`](../configs/paper_trading.json).

Les empreintes SHA-256 permettent de contrôler l'intégrité du modèle
et des scripts de la stratégie.

## 3. Collecte et préparation des données

Les données journalières d'IWM et de SPY sont collectées depuis Yahoo Finance
avec la bibliothèque `yfinance`, en conservant les conventions du D02.

Les contrôles réalisés concernent :

- La disponibilité des séances clôturées.
- La synchronisation des dates IWM et SPY.
- La cohérence des prix OHLCV.
- L'absence de doublons et de valeurs manquantes.
- La sauvegarde horodatée des données collectées.

### Résultats de la collecte initiale

| Indicateur | Résultat |
|---|---:|
| Première séance disponible | 02/01/2018 |
| Dernière séance disponible | 24/12/2026 |
| Nombre de séances par actif | 2 258 |
| Nouvelles séances depuis le D02 | 38 |
| Séances admissibles après le gel à l'initialisation | 0 |

Les données antérieures au gel servent uniquement à initialiser
les variables et à actualiser la volatilité conditionnelle.

## 4. Prévisions Random Forest + GARCH

Les 30 variables explicatives du D05 sont reconstruites à chaque clôture.

| Type de variable | Nombre |
|---|---:|
| Rendements contemporains | 2 |
| Rendements retardés | 10 |
| Moyennes mobiles | 6 |
| Volatilités historiques | 6 |
| Momentum | 6 |
| **Total** | **30** |

Le modèle Random Forest optimisé est utilisé sans réentraînement
et sans standardisation supplémentaire.

La volatilité GARCH est actualisée récursivement à partir des erreurs
de prévision connues à chaque clôture.

### Vérification des modèles

| Contrôle | Résultat |
|---|---:|
| Prévisions RF reproduites sur Validation | 501 |
| Actualisations GARCH reproduites sur Validation | 500 |
| Actualisations GARCH jusqu'au 24/12/2026 | 498 |
| Prévision simple d'initialisation | −0,05232 % |
| Volatilité journalière d'initialisation | 1,26037 % |

Ces résultats correspondent à l'initialisation et sont exclus
du journal officiel de Paper Trading.

## 5. Règles de décision et d'exécution

Les règles définies dans le D06 sont conservées.

| Signal | Décision |
|---|---|
| BUY | Acheter ou renforcer une position |
| SELL | Liquider la position |
| REDUCE | Réduire l'exposition selon le risque prévu |
| HOLD | Conserver la position existante |
| CASH | Rester en liquidités |

Le dimensionnement de la position dépend de la volatilité prévue
par GARCH.

$$
w_t = \min\left(1,\frac{0.15}{\sigma_t\sqrt{252}}\right)
$$

Le fonctionnement chronologique respecte les étapes suivantes :

1. Observation des informations disponibles à la clôture de t.
2. Calcul des prévisions de rendement et de volatilité.
3. Génération du signal, de l'exposition cible et de sa justification.
4. Exécution fictive éventuelle à l'ouverture de t+1.
5. Application des frais et du glissement.
6. Valorisation du portefeuille à la clôture de t+1.

Seules les positions détenues pendant la nuit bénéficient ou subissent
le rendement entre la clôture précédente et l'ouverture.

## 6. Validation du moteur de simulation

Le moteur de Paper Trading a été comparé au moteur de backtesting D06
sur les 501 décisions de validation.

| Indicateur | Backtest D06 | Moteur D08 |
|---|---:|---:|
| Nombre de décisions | 501 | 501 |
| Transactions | 49 | 49 |
| Coûts totaux | 2 862,62 USD | 2 862,62 USD |
| Capital final | 103 873,11 USD | 103 873,11 USD |
| Rendement cumulé | 3,8731 % | 3,8731 % |

La concordance des résultats confirme la cohérence du moteur
de simulation avec les règles du D06.

Ces performances historiques sont distinctes des résultats
du Paper Trading prospectif.

## 7. Sauvegarde du portefeuille

Le portefeuille virtuel est conservé dans une base SQLite afin
d'assurer la continuité entre les différentes séances.

| Fichier | Description |
|---|---|
| `data/paper_trading/portfolio.sqlite3` | Portefeuille et historique permanent |
| `reports/paper_trading/portfolio_state.json` | État actuel du portefeuille |
| `reports/paper_trading/journal.csv` | Journal des décisions et transactions |
| `data/paper_trading/snapshots/` | Données de marché horodatées |
| `reports/paper_trading/forecasts/` | Prévisions quotidiennes archivées |

Le système contrôle les doublons, les incohérences comptables,
les modifications des archives et les décisions antidatées.

## 8. Journal des cinq séances de Paper Trading

Le [journal exporté](../reports/paper_trading/journal.csv) documente la séance du 28 décembre.
À la clôture, le RF prévoit +0,0253 % pour le 29 décembre et GARCH estime une volatilité
journalière de 1,1921 %. Le seuil de 0,20 % n’est pas franchi. Le portefeuille reste en liquidités.
Le signal vise l’ouverture suivante. Aucune décision antérieure n’était à exécuter le 28.

| Séance | Date prévue | Signal | Transaction | Capital (USD) | Statut |
|---|---|---|---|---:|---|
| 1 | 28/12/2026 | CASH | Aucune | 100 000,00 | Documentée |
| 2 | 29/12/2026 | — | — | — | En attente |
| 3 | 30/12/2026 | — | — | — | En attente |
| 4 | 31/12/2026 | — | — | — | En attente |
| 5 | 04/01/2027 | — | — | — | En attente |

Une séance sans transaction reste valide lorsque la décision
est justifiée par les règles de la stratégie.

Les résultats seront complétés à partir du journal exporté
après chaque séance effectivement observée.


## 9. Conclusion provisoire

Le moteur de Paper Trading est opérationnel et reproduit les résultats
du backtesting D06 sur les données de validation.

L'infrastructure permet la collecte quotidienne des données,
la génération des prévisions, la simulation des transactions
et la conservation de l'état du portefeuille.

L'évaluation prospective reste en cours. La conclusion définitive
portera sur les cinq séances réellement observées, les performances
nettes, les coûts, le turnover et le respect des règles de décision.
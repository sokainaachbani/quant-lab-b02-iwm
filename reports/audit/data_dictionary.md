
# Dictionnaire des données — Projet B02 (IWM)

## 1. Présentation

Ce dictionnaire décrit les données financières quotidiennes des ETF IWM et SPY utilisées dans le projet.

- IWM : iShares Russell 2000 ETF.
- SPY : SPDR S&P 500 ETF.
- Source : Yahoo Finance.
- Fréquence : journalière.
- Convention de prix : `auto_adjust=True` dans yfinance.
- Les prix OHLC sont ajustés par Yahoo Finance.
- Le volume n'est pas ajusté.

## 2. Dictionnaire des colonnes des fichiers bruts

Les fichiers `IWM.csv` et `SPY.csv` contiennent les colonnes suivantes :

| Colonne | Type | Signification |
|---|---|---|
| Date | Date (YYYY-MM-DD) | Date de la séance boursière |
| Open | Numérique (float) | Prix d'ouverture ajusté |
| High | Numérique (float) | Prix le plus haut ajusté de la séance |
| Low | Numérique (float) | Prix le plus bas ajusté de la séance |
| Close | Numérique (float) | Prix de clôture ajusté |
| Volume | Entier | Nombre de parts échangées |

## 3. Dictionnaire du fichier préparé IWM_SPY.csv

Le fichier `IWM_SPY.csv` contient les données des deux ETF uniquement pour les dates communes.

| Colonne | Type | Signification |
|---|---|---|
| Date | Date (YYYY-MM-DD) | Date de cotation commune |
| IWM_Open | Numérique (float) | Prix d'ouverture ajusté de IWM |
| IWM_High | Numérique (float) | Prix le plus haut ajusté de IWM |
| IWM_Low | Numérique (float) | Prix le plus bas ajusté de IWM |
| IWM_Close | Numérique (float) | Prix de clôture ajusté de IWM |
| IWM_Volume | Entier | Volume échangé de IWM |
| SPY_Open | Numérique (float) | Prix d'ouverture ajusté de SPY |
| SPY_High | Numérique (float) | Prix le plus haut ajusté de SPY |
| SPY_Low | Numérique (float) | Prix le plus bas ajusté de SPY |
| SPY_Close | Numérique (float) | Prix de clôture ajusté de SPY |
| SPY_Volume | Entier | Volume échangé de SPY |

## 4. Remarques

- Les prix sont exprimés en dollars américains (USD).
- Les dates correspondent aux séances de marché, et non à toutes les dates calendaires.
- Les week-ends et jours fériés boursiers ne constituent pas des données manquantes.
- Les données préparées sont issues de la synchronisation des fichiers bruts IWM et SPY.

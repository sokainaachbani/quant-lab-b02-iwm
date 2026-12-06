# Données du projet — QUANT LAB B02 (IWM)

## 1. Provenance et acquisition
- **Source :** Yahoo Finance (`yfinance`)
- **Instruments :**
  - `IWM` : iShares Russell 2000 ETF (actif principal — petites capitalisations américaines)
  - `SPY` : SPDR S&P 500 ETF (benchmark grandes capitalisations)
- **Fréquence :** Journalière (`1d`)
- **Fenêtre couverte :** `2018-01-02` au `2026-10-30` (2 220 séances communes)
- **Date d'acquisition du snapshot local :** `2026-11-14T12:48:44+00:00` (voir [raw/metadata.json](raw/metadata.json))
- **Convention d'ajustement :** `auto_adjust=True` — les prix `Open`, `High`, `Low`, `Close` sont ajustés des dividendes et splits ; `Volume` n'est pas ajusté.

## 2. Organisation et schéma des fichiers

### `data/raw/`
- `IWM.csv` & `SPY.csv` : séries OHLCV brutes téléchargées depuis Yahoo Finance (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`).
- `metadata.json` : métadonnées complètes du téléchargement et horodatage UTC.

### `data/processed/`
- `IWM_SPY.csv` : fusion chronologique des deux ETF sur les dates de cotation communes (2 220 lignes, colonnes préfixées `IWM_*` et `SPY_*`).
- `IWM_SPY_returns.csv` : rendements logarithmiques journaliers $r_t = \ln(P_t / P_{t-1})$ (`IWM_Return`, `SPY_Return`) et variable explicative retardée (`SPY_Return_lag1`).

### `data/processed/econometric_splits/`
Découpage chronologique strict sans chevauchement (utilisé pour D03 et D04) :
- `train.csv` : `2018-01-01` à `2022-12-31` (1 257 observations)
- `validation.csv` : `2023-01-01` à `2024-12-31` (502 observations)
- `test.csv` : `2025-01-01` à `2026-10-30` (459 observations)

### `data/processed/ml_splits/`
Variables explicatives brutes (non normalisées) construites à la clôture $t$ pour prévoir le rendement `Target` de la séance suivante $t+1$ (`Target_Date`), sans fuite d'information future (30 features : rendements courants, lags 1/2/3/5/10, moyennes mobiles, volatilités et momentum sur 5/10/20 séances) :
- `train_features.csv` : 1 237 observations
- `validation_features.csv` : 501 observations
- `test_features.csv` : 458 observations
- `features_metadata.json` : documentation des 30 features et de leur disponibilité temporelle.

### `data/processed/ml_ready/`
Mêmes jeux de données après standardisation par `StandardScaler` ajusté **exclusivement sur Train** :
- `train_ml.csv`, `validation_ml.csv`, `test_ml.csv`
- `standard_scaler.joblib` : objet scaler sauvegardé
- `ml_metadata.json` : métadonnées de normalisation et séparation des splits.

## 3. Reproductibilité
Pour regénérer l'ensemble des données préparées depuis le snapshot local :
1. `python src/prepare_data.py`
2. `python src/audit_data.py`
3. `python src/prepare_econometric_data.py`
4. `python src/split_econometric_data.py`
5. `python src/features.py`
6. `python src/prepare_ml.py`

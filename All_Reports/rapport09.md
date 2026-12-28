# D09 — Reproductibilité et tests
## B02 · IWM — Petites capitalisations américaines

## 1. Objectif

Ce livrable garantit la reproductibilité complète du projet **Quant Lab B02 (IWM)**, depuis l'installation des dépendances jusqu'à l'exécution des tests automatisés, du moteur de paper trading et de l'application Web Streamlit, sans exposition de secrets.

---

## 2. Environnement et dépendances épinglées

L'environnement de référence validé sous Windows repose sur **Python 3.11.9**. Les versions exactes des bibliothèques testées sont figées dans [requirements-demo.txt](../requirements-demo.txt) (démonstration hors ligne) et [requirements.txt](../requirements.txt) (environnement complet) :

| Composant | Version épinglée | Rôle |
|---|---|---|
| `streamlit` | `1.67.0` | Interface Web (6 espaces fonctionnels) |
| `plotly` | `7.2.0` | Graphiques interactifs |
| `pandas` / `numpy` / `scipy` | `3.1.1` / `2.4.6` / `1.17.1` | Calcul scientifique et séries temporelles |
| `statsmodels` / `arch` | `0.15.0` / `9.0.0` | Économétrie (ARIMA/SARIMA/SARIMAX, ARCH/GARCH) |
| `scikit-learn` / `joblib` | `1.9.1` / `1.6.0` | Modèles ML et sérialisation (aligné avec D05) |
| `torch` / `xgboost` | `2.15.0` / `3.2.0` | Deep Learning (MLP/LSTM/GRU) et boosting |
| `optuna` / `yfinance` | `5.1.0` / `1.8.0` | Optimisation Train et collecte de marché |
| `pandas-market-calendars` | `5.7.3` | Calendrier NYSE pour le suivi D08 |
| `pytest` / `python-dotenv` / `matplotlib` / `tzdata` | `9.2.0` / `1.2.4` / `3.11.2` / `2026.6` | Tests, variables locales, figures et fuseaux |

L'épinglage à `scikit-learn==1.9.1` assure la compatibilité exacte avec les modèles et le `StandardScaler` gelés dans [frozen_models_manifest.json](../models/optimized/frozen_models_manifest.json), sans avertissement `InconsistentVersionWarning`.

---

## 3. Seeds, configurations et intégrité

- **Graine aléatoire (`seed`)** : `42` (fixée dans le manifeste D05 `models/optimized/frozen_models_manifest.json`).
- **Paramètres de risque** : `reports/risk_ml/parametres_train.csv` (GARCH(1,1) Student sur résidus Train de Random Forest).
- **Gel D08 (`B02-D08-v1`)** : [configs/paper_trading.json](../configs/paper_trading.json) verrouille par **SHA-256** le modèle `models/optimized/random_forest.joblib` et les scripts `src/strategy.py`, `src/backtest.py`, `src/forecast_volatility_ml.py` et `src/ml_common.py`.
- **Sécurité et fichiers exclus** :
  - Aucun secret ou clé API présent dans le code suivi ni dans l'historique ; le modèle de configuration reste [`.env.example`](../.env.example).
  - [.gitignore](../.gitignore) exclut `.env`, `.streamlit/secrets.toml`, `.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`, `reports/paper/` et les archives `*.zip`.
  - La base officielle D08 [data/paper_trading/portfolio.sqlite3](../data/paper_trading/portfolio.sqlite3) déjà versionnée est conservée intacte (`1` ligne, `0` séance exécutée avant le `28/12/2026` à `21:30` Casablanca).

---

## 4. Validation dans un nouvel environnement virtuel isolé

Une installation complète a été testée à partir d'un environnement virtuel neuf (`Python 3.11.9`) créé via `python -m venv` puis `pip install -r requirements.txt` :

| Commande exécutée | Résultat observé |
|---|---|
| `python -m pip check` | `No broken requirements found.` (`exit 0`) |
| `python -m pytest -q tests -W error::sklearn.exceptions.InconsistentVersionWarning` | **`345 passed in 72.18s`** (`0` échec, `0` avertissement) |
| `python -m ui_b02.verifier` | `OK · Six vues, quatre graphiques, essai RF, GARCH, deux VaR, deux coûts et rejeu.` (`exit 0`) |
| `python -m src.paper_daily --check` | Contrôles SHA-256 et D05 `[OK]`, `Séances enregistrées : 0 / 5` (`exit 0`) |
| `python -m streamlit run app.py --server.address 127.0.0.1` | Démarrage Uvicorn/Streamlit confirmé depuis la racine du dépôt |

---

## 5. Guide utilisateur et limites

Les instructions complètes d'installation sous Windows, de lancement (`streamlit run app.py` et `Lancer.cmd`), de navigation dans les 6 espaces fonctionnels (incluant l'onglet en lecture seule *Suivi officiel D08*), de suivi quotidien D08 et de reproduction des tests sont documentées dans [README.md](../README.md).

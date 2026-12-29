# QUANT LAB – Trading Intelligent B02
## 1. Présentation du projet
Ce projet consiste à développer une application Web de trading quantitatif permettant d'analyser les données financières réelles, de construire des modèles de prévision et de simuler des stratégies de trading.
L'application utilise des méthodes statistiques, économétriques et d'intelligence artificielle pour prévoir les rendements et les risques d'un actif financier, puis transformer ces prévisions en décisions de trading.
Le développement est réalisé avec Python et Streamlit.
## 2. Identification du projet
- **Module :** Trading Intelligent
- **Projet :** QUANT LAB
- **Variante :** B02
- **Actif principal :** IWM (iShares Russell 2000 ETF)
- **Benchmark :** SPY (SPDR S&P 500 ETF)
- **Capital initial :** 100 000 USD virtuels
- **Type de trading :** Long / Cash
- **Environnement :** Python et Streamlit
## 3. Membres du binôme
- Étudiant 1 : Sokaina Achbani
- Étudiant 2 : Meryem Iazza
## 4. Question Scientifique
Une prévision de rendement exploitable survit-elle aux épisodes de turbulence des petites capitalisations ?
Cette question vise à déterminer si les modèles de prévision des rendements de l'actif IWM restent pertinents lorsque le marché connaît des périodes de forte volatilité.

L'étude consiste notamment à comparer les performances des modèles et des stratégies pendant deux régimes de marché :

Régime de faible volatilité : périodes caractérisées par des fluctuations relativement faibles des rendements.

Régime de forte volatilité : périodes caractérisées par des fluctuations plus importantes et une incertitude accrue.

L'objectif est d'évaluer la robustesse des prévisions et leur capacité à produire des signaux de trading exploitables dans différentes conditions de marché.
## 5. Actifs financiers étudiés
Le projet utilise deux actifs financiers :

**IWM (iShares Russell 2000 ETF)** : actif principal de l'étude. Cet ETF suit l'indice Russell 2000, composé principalement de petites entreprises américaines (small caps).

**SPY (SPDR S&P 500 ETF)** : actif de référence utilisé pour comparer les performances de IWM avec celles du marché américain des grandes capitalisations.
Les données étudiées comprennent les prix d'ouverture (Open), de clôture (Close), les plus hauts (High), les plus bas (Low) et les volumes échangés (Volume), à une fréquence quotidienne.
## 6. Objectifs du projet
Les principaux objectifs sont :

1. Collecter et préparer les données historiques de IWM et SPY.
2. Réaliser une analyse exploratoire des données financières.
3. Étudier les rendements et la volatilité des actifs.
4. Développer et comparer plusieurs modèles de prévision.
5. Construire des stratégies de trading à partir des prévisions obtenues.
6. Évaluer les stratégies à l'aide du backtesting.
7. Mettre en place un environnement de paper trading.
8. Comparer les résultats selon les régimes de volatilité.
## 7. Modélisation et prévision
Le projet consiste à construire et comparer plusieurs familles de modèles afin de prévoir les rendements de l'actif IWM et d'évaluer le risque associé.
| Famille | Modèles retenus | Objectif |
|---|---|---|
| Références simples | Buy-and-Hold, Cash, Naïf, Moyenne historique, Moyenne mobile | Établir des stratégies et prévisions de référence. |
| Économétrie de la moyenne | ARIMA, SARIMA, SARIMAX | Prévoir le rendement journalier futur et étudier l'apport d'une éventuelle saisonnalité et des variables explicatives retardées. |
| Économétrie du risque | Test ARCH, GARCH(1,1) | Détecter les effets ARCH et prévoir la volatilité conditionnelle de IWM. |
| Machine Learning | Ridge Regression, Random Forest | Prévoir les rendements à partir des informations financières passées. |
| Deep Learning | MLP compact | Prévoir les rendements à l'aide d'un réseau de neurones entraîné selon un protocole temporel. |
| Approfondissement facultatif | LSTM ou TCN | Explorer des architectures avancées pour les séries temporelles. |
## 8. Technologies et outils
Les technologies envisagées pour la réalisation du projet sont :
| Rôle | Technologie à utiliser |
|---|---|
| Langage et environnement | Python 3.11+ ; VS Code ; Jupyter Notebook ; venv |
| Interface Web | Streamlit |
| Tableaux et calculs | Pandas, NumPy, SciPy |
| Graphiques | Plotly |
| Économétrie | Statsmodels, ARCH |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch (MLP,LSTM) |
| Conservation des données | CSV |
| Versionnement et tests | GitHub, Pytest, requirements.txt |
| Marché historique | yfinance |
| Trading simulé | Moteur local Python |
| Déploiement SaaS | Streamlit Community Cloud |
## 9. Stratégie de trading et gestion du risque
La stratégie repose sur deux positions possibles :

-Long : investir dans l'actif lorsque le signal est favorable.

-Cash : conserver le capital en dehors du marché lorsque le signal n'est pas favorable.

Les règles de simulation sont les suivantes :

Capital initial virtuel : 100 000 $.

Positionnement : long ou cash uniquement.

Frais de transaction : 0,05 % par transaction.

Slippage : 0,05 % par transaction.

Coût total prévu : 0,10 % à l'achat et 0,10 % à la vente.

Une analyse de sensibilité sera réalisée avec des coûts doublés.

Les performances seront étudiées en tenant compte des coûts de transaction, du risque et du nombre de transactions.

## 10. Répartition des tâches

Le travail est réparti entre les deux membres du binôme selon leurs responsabilités techniques, tout en assurant une collaboration lors de l'intégration et de l'évaluation finale.

### Étudiant 1 : Sokaina Achbani
**Data Analysis & Économétrie**
- Collecte et préparation des données financières (IWM et SPY).
- Analyse exploratoire des données (EDA) et étude de la volatilité.
- Développement des modèles de référence (Buy-and-Hold, Cash, Naïf, Moyenne historique et Moyenne mobile).
- Implémentation des modèles économétriques (ARIMA, SARIMA, SARIMAX et GARCH).
- Développement de la partie visualisation et analyse des données dans Streamlit.

### Étudiant 2 : Meryem Iazza
**Intelligence Artificielle & Trading**
- Feature Engineering et préparation des variables explicatives.
- Développement des modèles Machine Learning (Ridge Regression et Random Forest).
- Développement du modèle Deep Learning (MLP).
- Implémentation des stratégies de trading et du moteur de Backtesting.
- Développement du module de Paper Trading et de la visualisation des performances.

### Travail collaboratif
Les deux membres participent conjointement à :
- La comparaison et l'évaluation des modèles.
- L'étude des performances selon les régimes de volatilité.
- L'intégration finale de l'application Streamlit.
- Les tests, la validation des résultats et la rédaction du rapport.


---

## 11. Application Web Streamlit (D07) — Lancement, parcours et tests

L'application Streamlit du livrable D07 intègre les six espaces fonctionnels obligatoires, le mode démonstration hors ligne ainsi que le suivi de paper trading.

### Prérequis et installation sous Windows

L'environnement de référence validé repose sur **Python 3.11.9** (compatible Python 3.11+). Toutes les dépendances exactes sont épinglées dans `requirements.txt` (environnement complet) et `requirements-demo.txt` (démonstration hors ligne légère), incluant notamment `scikit-learn==1.9.1` conformément au manifeste `models/optimized/frozen_models_manifest.json`.

Depuis la racine du dépôt dans PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour une installation légère dédiée uniquement à la démonstration hors ligne (sans réentraînement PyTorch/XGBoost, sans téléchargement Yahoo Finance ni suite `pytest`) :

```powershell
python -m pip install -r requirements-demo.txt
```

### Lancement de l'application Streamlit

Avec l'environnement virtuel activé, depuis la racine du dépôt :

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Sous Windows, un double-clic sur `Lancer.cmd` détecte automatiquement un environnement `.venv` ou `venv` local. L'application s'ouvre sur `http://127.0.0.1:8501`.

### Références des calculs, seeds et reproductibilité

- **Graine aléatoire (`seed`)** : `42` (modèles D05 gelés dans `models/optimized/frozen_models_manifest.json`).
- **Paramètres de risque** : `reports/risk_ml/parametres_train.csv` (GARCH(1,1) Student sur résidus Train de Random Forest).
- **Contrôle d'intégrité D08** : `configs/paper_trading.json` verrouille les empreintes SHA-256 du modèle Random Forest et des scripts `src/strategy.py`, `src/backtest.py`, `src/forecast_volatility_ml.py` et `src/ml_common.py`.
- **Séparation des données** : Train (`2018–2022`), Validation (`2023–2024`), Test (`2025–2026`, jamais utilisé pour optimiser ou sélectionner les modèles).

### Guide de navigation des six espaces fonctionnels

1. **Marché** (`01`) — Sélection IWM ou SPY, graphiques prix/volume/rendements, contrôles qualité et mise à jour Yahoo Finance facultative.
2. **Modèles** (`02`) — Entraînement en session (économétrie, linéaires, arbres, boosting, MLP/LSTM/GRU), benchmark sur 501 séances de validation, résidus, matrices de confusion et classement des 19 références.
3. **Risque** (`03`) — Volatilité conditionnelle ARCH/GARCH, VaR et Expected Shortfall (95 % et 99 %), tests de couverture de Kupiec et comparaison des 11 modèles.
4. **Stratégie** (`04`) — Règle décisionnelle explicite, signal daté après clôture, motif, quantité cible et simulateur interactif « Et si… ».
5. **Backtest** (`05`) — Courbe de capital net, opérations, frais (`0,10 %` et scénario doublé `0,20 %`), drawdown, régimes de volatilité B02 (Forte / Faible) et comparaison Buy & Hold / Cash.
   - **Test** charge les 458 décisions et les trois portefeuilles de `reports/backtest_test/`. Les essais de modèles restent réservés à la validation.
   - **Régimes B02** compare les rendements composés par régime et la rotation moyenne par séance. Sur Test, consulter aussi les erreurs RF face à une prévision nulle. **Validation / Test** compare les durées et les performances annualisées à coûts identiques.
6. **Paper trading** (`06`) comprend cinq onglets.
   - **Prévision IWM** affiche la dernière prévision archivée. Avec les dépendances complètes, **Recalculer hors ligne** vérifie le résultat sur les cours archivés. **Actualiser depuis Yahoo Finance** utilise les séances NYSE clôturées depuis au moins 30 minutes. Le signal pédagogique part de 100 % de liquidités. Ces actions ne passent aucun ordre et ne créent aucune séance D08.
   - **Démo hors ligne** : rejeu pas à pas sur Validation (2023–2024) sans réseau.
   - **Nouvelles séances** & **Journal enregistré** : simulateur local D07 (`reports/paper/portefeuille.sqlite`, non versionné).
   - **Suivi officiel D08** : vue **strictement en lecture seule** des fichiers officiels D08 (`configs/paper_trading.json`, `reports/paper_trading/portfolio_state.json`, `reports/paper_trading/journal.csv`), affichant la version gelée, le compteur de séances (`0 / 5` à l'initialisation), le capital, les positions, le journal et son export CSV.

### Distinction entre analyse historique, démonstration et suivi prospectif officiel

- **Analyse historique (D02–D06)** : évaluation scientifique figée sur Train (`2018–2022`), Validation (`2023–2024`) et Test (`02/01/2025–30/10/2026`).
- **Démonstration hors ligne (D07)** : exploration interactive et rejeu des 501 séances de Validation dans Streamlit sans modifier aucun fichier officiel.
- **Suivi prospectif officiel (D08)** : simulation sur de nouvelles séances réelles postérieures au gel `B02-D08-v1` (`27/12/2026 à 14:10:32 UTC`), enregistrée uniquement via les commandes CLI D08 :

```powershell
python -m src.paper_daily --check
python -m src.paper_daily
```

Uniquement sur le poste responsable du suivi, exécuter le traitement 30 minutes au moins après la clôture et avant l’ouverture suivante selon le calendrier NYSE. Vérifier d’abord que la date, le nombre de séances et le capital SQLite correspondent aux exports dans **Suivi officiel D08**. En cas d’écart, suspendre le traitement et vérifier la base originale. Ne jamais réinitialiser, fusionner deux bases ou rejouer une séance déjà enregistrée.

#### Démonstration reproductible hors ligne

1. Dans **Modèles**, choisir **Arbres**, puis **Random Forest** et lancer un essai. Comparer ses scores dans **Benchmark**. Dans **Risque**, comparer les dépassements à 95 % et 99 %.
2. Dans **Stratégie**, montrer la clôture du 05/01/2023 puis les 409 parts à l’ouverture du 06/01. Dans **Paper trading → Démo hors ligne**, sélectionner 3, 4 puis 6 séances pour voir achat, réduction et vente.
3. Dans **Backtest → Test**, afficher le capital, les régimes et la rotation, puis doubler les coûts. Revenir à 0,10 % avant **Validation / Test**.
4. Dans **Paper trading**, distinguer **Prévision IWM** et **Suivi officiel D08**. Seules les lignes prospectives du journal comptent pour les cinq séances.

### Reproduction des tests et contrôles

Depuis la racine du dépôt, avec l'environnement virtuel complet activé :

```powershell
python -m pip check
python -m pytest -q tests -W error::sklearn.exceptions.InconsistentVersionWarning
python -m ui_b02.verifier
python -m src.paper_daily --check
```

### Limites connues

- Le mode en ligne (collecte Yahoo Finance dans *Marché* et `src/paper_daily.py`) dépend de la disponibilité réseau de `yfinance` ; le mode démonstration reste entièrement utilisable hors ligne.
- Aucune connexion à un courtier réel : toutes les opérations sont simulées avec un capital fictif de `100 000 USD`.
- `src/paper_daily.py` applique un contrôle strict du calendrier NYSE sans rattrapage : toute séance manquée après l'ouverture suivante bloque l'ajout automatique.
- Le simulateur interactif D07 (`reports/paper/portefeuille.sqlite`) et le suivi officiel D08 (`data/paper_trading/portfolio.sqlite3`) sont volontairement séparés pour protéger l'intégrité du journal officiel.

# Quant Lab · B02 IWM

Première version de l’application Streamlit du D07. Elle affiche les données de validation 2023–2024 en local, sans télécharger de cours, entraîner de modèle ou passer d’ordre. Le jeu Test reste à l’écart.

## 1. Lancer depuis PowerShell

Extraire le ZIP à la racine du dépôt existant. Le fichier `app.py` doit se trouver au même niveau que `data`, `reports` et `src`. Conserver le dossier `.streamlit` pour le thème. En cas de fichier déjà présent, comparer avant de remplacer.

Dans l’environnement Python utilisé pour le projet, exécuter depuis la racine du dépôt

```powershell
python -m streamlit run app.py
```

Ouvrir l’adresse locale indiquée par Streamlit. Pour arrêter le serveur, utiliser Ctrl+C dans PowerShell. Si Streamlit ou Plotly est absent ou si la version de Streamlit refuse l’argument `width`, installer les dépendances de l’interface avant de relancer.

```powershell
python -m pip install "streamlit>=1.52,<2" "plotly>=5" pandas numpy
```

## 2. Vérifier la page Marché

1. Garder IWM et toute la période. La dernière clôture affichée est de 217,03 USD sur 502 séances.
2. Passer à SPY. Les cartes et les volumes se mettent à jour. Les deux courbes partent de 100 pour faciliter la comparaison.
3. Sélectionner « Chandeliers » et une période courte, puis ouvrir « Données, qualité et export » pour récupérer l’extrait.
4. Le bouton « Relire les CSV » vide le cache et recharge les résultats locaux. Il ne lance aucune mise à jour externe.

Le gain de 30,85 % d’IWM compare deux clôtures ajustées. Le Buy & Hold du D06 débute à l’ouverture suivante et paie des coûts. Ces deux chiffres répondent donc à des questions différentes.

## 3. Comprendre le code

- Dans `app.py`, le dictionnaire `pages` relie les boutons aux fonctions. Streamlit réexécute la page à chaque interaction. La variable `st.session_state.page` garde en mémoire la vue active.
- Dans `ui_b02/commun.py`, la fonction `lire` lit un CSV et convertit les dates. Le cache évite de relire les fichiers à chaque clic.
- Dans `ui_b02/marche.py`, la fonction `afficher` filtre les dates, calcule les indicateurs et construit les graphiques. La base 100 vaut 100 fois le cours divisé par la première clôture filtrée.
- Dans `ui_b02/validation.py`, les vues relient prévisions, risque et décisions aux résultats historiques. Les 502 clôtures permettent de calculer 501 rendements entre deux séances consécutives. La date du signal et celle de son exécution restent distinctes.

## 4. Contrôler la démo

Depuis la racine, lancer si besoin

```powershell
python -m ui_b02.verifier
```

Ce contrôle utilise les repères du D06 fourni. Le premier achat a été décidé le 5 janvier 2023 et exécuté le 6 janvier pour 409 parts. La VaR à 95 % est dépassée 21 fois, celle à 99 % six fois. Dans Backtest, doubler les coûts fait passer le rendement net de 3,87 % à 0,98 %.

Les fichiers suivants sont lus dans le dépôt existant et ne sont pas dupliqués dans l’archive.

- `data/processed/econometric_splits/validation.csv`
- `reports/risk_ml/B02_RF_GARCH_validation.csv`
- `reports/backtest/journal_validation.csv`
- `reports/backtest/journal_costs_validation.csv`
- `reports/backtest/cost_sensitivity_validation.csv`

## Suite du D07

Les vues actuelles permettent de consulter des résultats déjà calculés. Il reste notamment à intégrer la mise à jour contrôlée du marché, le laboratoire d’entraînement et de comparaison des modèles, et le journal des nouvelles séances simulées du D08. Le bouton Paper trading reste désactivé jusque-là.

# D07 · Étape 5.3 · ARIMA, SARIMA et SARIMAX

## Installation

Après les étapes Modèles et Correctif Baselines, arrêter Streamlit, puis extraire ce complément à la racine du dépôt. Seul `ui_b02/laboratoire.py` remplace un fichier existant. Conserver les autres modules, notamment `ui_b02/comparaison.py`. Le calcul utilise statsmodels, déjà prévu dans les dépendances du projet.

Depuis la racine dans PowerShell

```powershell
python -m pytest -q tests/test_d07_econometrie.py
python -m streamlit run app.py
```

## Premier essai

1. Dans Modèles, ouvrir « Entraîner un modèle · ARIMA, SARIMA ou SARIMAX ».
2. Garder ARIMA et l’ordre (0, 0, 1), puis cliquer sur « Entraîner ARIMA ». Cet ordre modélise le rendement autour d’une moyenne en tenant compte de l’erreur de prévision précédente.
3. Le nouvel essai est sélectionné avec la série ARIMA enregistrée, si disponible. Comparer les scores puis ouvrir Journal. La première décision date du 3 janvier 2023 et sa cible du 4 janvier.
4. Dans Prévisions, décocher « Afficher les rendements observés » pour voir les prévisions seules. Deux courbes presque identiques se superposent. L’écart maximal est indiqué dans le panneau d’entraînement.
5. Dans Résidus, les barres montrent le rendement observé moins la prévision. Le bouton d’export fournit les résultats datés. Les essais restent en mémoire dans cet onglet Streamlit. Un nouvel essai de la même famille remplace le précédent.

## Repères sur les données de l’archive D03

| Famille | Ordre | Saison | Sens correct | MAE |
|---|---|---|---:|---:|
| ARIMA | (0,0,1) | Aucune | 267 / 501 | 0,009981 |
| SARIMA | (1,0,1) | (1,0,1,5) | 236 / 501 | 0,010112 |
| SARIMAX | (1,0,1) | (1,0,1,5) | 241 / 501 | 0,010200 |

Les versions des bibliothèques numériques peuvent entraîner de légers écarts. Le premier choix de chaque menu reprend les réglages des exports utilisés. La grille est celle du D03 avec cinq configurations ARIMA et trois configurations pour chaque famille saisonnière. Les critères AIC et BIC sont calculés sur Train. Pour comparer les prévisions, lire les erreurs et le taux de direction sur les 501 mêmes cibles.

## Protocole

Les paramètres sont ajustés sur les 1 257 rendements IWM du fichier économétrique Train. Le Ridge emploie 1 237 lignes car la construction des variables et de la cible décale sa période utilisable. Les essais lisent uniquement les deux fichiers train.csv et validation.csv du dossier `data/processed/econometric_splits`.

La prévision à un pas utilise le passé disponible. Les paramètres restent fixes. Le filtre met à jour son état à chaque nouvelle observation. Les prévisions sont calculées en un seul passage du filtre pour limiter le temps de calcul. Les tests comparent le résultat à une boucle explicite et vérifient qu’un changement futur ne modifie pas une prévision antérieure.

La première observation de validation actualise le filtre. Les 501 cibles suivantes servent au classement commun. Pour SARIMAX, la variable SPY_Return_lag1 de la séance cible correspond au rendement SPY connu à la clôture de décision. Les observations Train et Validation sont séparées et les CSV d’origine restent inchangés.

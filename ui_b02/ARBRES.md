# D07 · Étape 5.4.2 · Arbre de décision et Random Forest

Ce complément s’applique après l’étape des modèles linéaires. Le seul fichier remplacé est `ui_b02/laboratoire.py`. Il ajoute un import et ouvre le nouveau panneau. Les deux modules, le guide et les tests sont nouveaux.

## Démarrage dans PowerShell

À la racine du projet après extraction

```powershell
python -m pytest -q tests/test_d07_arbres.py
python -m streamlit run app.py
```

Ouvrir **Modèles**, puis **Entraîner un modèle · Arbre de décision ou Random Forest**. Cliquer sur **Expliquer les réglages du D05** pour consulter les paramètres. Ils sont lus à pleine précision dans `models/optimized/frozen_models_manifest.json`. Le réglage des hyperparamètres a déjà été effectué dans le D05.

## Suivre les trois chemins de l’arbre de décision

Après l’entraînement, choisir **Parcours d’une séance**. La première date est celle de la décision, la seconde celle du rendement à prévoir. Le chemin vert dépend seulement des variables disponibles à la décision. Les branches « Oui » et « Non » correspondent respectivement aux valeurs inférieures ou égales au seuil et aux valeurs supérieures. Le logiciel utilise les seuils complets et affiche des arrondis.

| Décision → cible | Chemin | Prévision | Effectif Train dans la feuille | Séances de validation dans la feuille |
|---|---|---:|---:|---:|
| 03/01/2023 → 04/01/2023 | Non → Oui | +0,0024 % | 1 102 | 479 |
| 28/02/2023 → 01/03/2023 | Oui | +1,2056 % | 75 | 15 |
| 14/11/2023 → 15/11/2023 | Non → Non | −1,2689 % | 60 | 7 |

L’arbre examine le rendement d’IWM décalé de cinq séances, puis, si nécessaire, la volatilité sur cinq séances. Chaque feuille donne la moyenne des cibles de Train du groupe. Les effectifs de validation indiquent à quelle fréquence la règle s’applique aux nouvelles observations. Les 479 séances du groupe central expliquent le long palier du graphique.

## Comprendre la forêt

Entraîner ensuite **Random Forest**. Choisir la décision du 3 janvier 2023 et observer l’arbre 1. Sa prévision vaut environ −0,3907 %. La moyenne des 150 arbres atteint environ +0,0235 %. Changer le numéro pour voir d’autres règles de décision sur la même séance. La prévision de la forêt reste fixe. Les effectifs dessinés pour un arbre de la forêt incluent les répétitions dues au tirage avec remise. Les grands schémas peuvent défiler.

**Importance des variables** présente la réduction relative de l’erreur quadratique sur Train attribuée aux séparations de chaque variable. Les proportions sont agrégées sur tous les arbres de la forêt. Elles ne mesurent ni la direction de l’effet ni une relation causale. Des variables corrélées peuvent se partager l’importance. L’export CSV contient les 30 variables et des proportions entre 0 et 1.

## Contrôles de reproduction

Les essais utilisent les 30 caractéristiques de `data/processed/ml_splits/train_features.csv` dans l’ordre D05. Les deux régressions scikit-learn sont ajustées sur les 1 237 lignes Train. Elles prévoient les 501 rendements logarithmiques de la validation à partir de `validation_features.csv`. Le calcul est local et utilise un seul processus pour la forêt. Aucun accès au jeu Test. Les essais restent en mémoire et ne changent ni les modèles gelés ni la stratégie du D06.

Les tests vérifient les paramètres contre `results/optimization/best_params.csv`, les séries contre `reports/risk_ml/volatilite_validation.csv` et la forêt contre `reports/risk_ml/B02_RF_GARCH_validation.csv`. Un écart absolu supérieur à 0,00000001 déclenche un avertissement dans l’application. Vérifier en priorité le manifeste, les deux fichiers de caractéristiques et la version de scikit-learn indiquée dans le manifeste.

| Modèle | MAE | RMSE | Directions correctes |
|---|---:|---:|---:|
| Arbre de décision | 0,010108 | 0,013045 | 265 sur 501 |
| Random Forest | 0,009933 | 0,012802 | 266 sur 501 |

Le score de direction mesure le signe prévu. Une seule bonne direction supplémentaire sur cette validation ne suffit pas à établir la supériorité future d’un modèle.

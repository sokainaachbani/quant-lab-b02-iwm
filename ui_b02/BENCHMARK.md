# Quant Lab B02 · Modèles et benchmark

## Installation après le GRU

Cette mise à jour complète le D07 avec la version GRU installée. Elle utilise ton environnement Python habituel et les fichiers déjà présents à la racine du projet. Elle contient uniquement les vues, les fonctions de comparaison et les tests. Elle ne remplace ni les données ni les scripts de calcul D05 et D06.

1. Arrête Streamlit avec Ctrl+C. Si tu veux retrouver des essais de cette session, exporte leurs CSV avant de quitter.
2. Sauvegarde tes éventuelles personnalisations. Six fichiers existants du dossier ui_b02 sont mis à jour ensemble, à savoir laboratoire.py, vue_arbres.py, vue_boosting.py, vue_mlp.py, vue_lstm.py et vue_gru.py.
3. Extrais ui_b02 et tests à côté de app.py. Accepte le remplacement des six fichiers de la version GRU si tu ne les as pas personnalisés.
4. Dans le terminal de ton environnement Python, à la racine du projet, exécute les commandes suivantes.

```powershell
python -m pytest -q tests/test_d07_benchmark.py
python -m streamlit run app.py
```

Interface testée sous Streamlit 1.69.0. L’apparence des boutons et des cartes peut varier avec une autre version.

## Entraînement

Choisis une famille, puis un modèle. Une seule fiche s’affiche à la fois. Au premier lancement, la page reprend le GRU. Les cartes du bas portent la mention « Résultats de référence » jusqu’à ce qu’un calcul soit disponible pour le modèle et le mode sélectionnés. Après entraînement, elles décrivent l’essai conservé. Modifier un réglage ne relance pas le modèle. Clique sur le bouton d’entraînement pour appliquer ce réglage.

## Mes essais

Chaque modèle conserve son dernier résultat dans la session Streamlit. Les modes de rejeu du MLP et de XGBoost restent séparés des entraînements. Explorer revient à la fiche. Comparer ouvre le benchmark avec l’essai et sa référence enregistrée si elle existe. Pour retirer un essai, ouvre sa fiche et utilise le bouton de retrait. Les résultats de la session disparaissent à la fermeture. Le CSV de cette vue contient les scores et les temps de calcul.

## Benchmark

Les 19 séries de référence du projet regroupent 14 modèles et cinq baselines. Le panneau Sources et contrôles permet de vérifier leur provenance. Le nombre disponible dépend des fichiers locaux. La validation couvre 501 séances cibles de 2023–2024. Les mesures reposent sur les mêmes dates pour chaque paire.

- **Prévisions** superpose deux séries. Décoche les rendements observés pour mieux voir les prévisions proches de zéro.
- **Résidus** représente le rendement observé moins le rendement prévu. Un résidu positif correspond à une sous-estimation. Les courbes sont exprimées en pourcentage, les statistiques et les CSV en rendement décimal.
- **Directions** affiche les observations en ligne et les prévisions en colonne. Lis les effectifs et les taux par ligne. Une ligne ou colonne « Nul » apparaît si nécessaire. Une prévision nulle manque une hausse ou une baisse. Le score équilibré est la moyenne des deux taux de détection, hors observations nulles.
- **Classement** propose six critères. MAE et RMSE sont triées par ordre croissant, les taux par ordre décroissant. Les valeurs complètes déterminent les rangs. Seules les références sont incluses par défaut. « Tout » ajoute les essais et les rejeux, même quand ils reproduisent une référence.
- **Journal** filtre les séances par année cible et par type d’erreur. Le filtre Désaccords retient les jours où les signes des deux prévisions diffèrent. Le CSV suit les filtres et l’ordre du tableau en conservant les valeurs décimales complètes.

## Une démonstration en trois étapes

1. Dans Benchmark, choisis LSTM et Random Forest, puis Directions. Chacun trouve 266 directions, dont 12 baisses pour le LSTM et 127 pour Random Forest.
2. Dans Classement, garde Références et Toutes. Trie par MAE puis par Score équilibré. Random Forest arrive en tête sur la MAE et Gradient Boosting sur le score équilibré.
3. Dans Journal, filtre les baisses manquées par le LSTM. Sur les deux années, il y en a 227 sur les 239 baisses réelles. Compare les prévisions des deux modèles pour ces dates.

Ces résultats mesurent la qualité des prévisions sur la validation. Ils ne suffisent pas à établir la rentabilité après frais.

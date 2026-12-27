# D07 · Explorer le MLP optimisé

## Installation

Ferme Streamlit avec Ctrl+C et extrais l’archive à la racine du projet quant-lab-b02-iwm, à côté de app.py. Elle complète la version D07 avec le diagnostic du boosting. Le seul fichier remplacé est ui_b02/laboratoire.py. Si tu as apporté des modifications à ce fichier, conserve-les et fusionne uniquement l’import de experience_mlp et son appel après experience_boosting.

Utilise ton environnement Python du D05 et du D07 avec PyTorch, NumPy, pandas, Streamlit, Plotly et pytest. Le manifeste D05 indique PyTorch 2.15.0+cpu. Le calcul fonctionne sur CPU.

```powershell
python -m pytest -q tests/test_d07_mlp.py
python -m streamlit run app.py
```

La mise à jour utilise les fichiers déjà présents dans ton projet, notamment les modules src/models/ du benchmark, src/ml_common.py, src/features.py, les données brutes de variables Train et Validation, models/optimized/frozen_models_manifest.json, models/optimized/mlp.pt, results/optimization/best_params.csv et results/ml/optimized/predictions/mlp_optimized_validation_predictions.csv. Le projet doit conserver leurs chemins relatifs.

## Première séance

Dans Modèles, ouvre « Entraîner un modèle · MLP ». Garde « Réentraîner sur Train » et clique sur « Entraîner le MLP ». L’essai reprend le modèle optimisé du benchmark. Le mode « Rejouer le modèle gelé » charge les poids déjà appris avec contrôle de l’empreinte du fichier fourni. Les deux modes peuvent être comparés à Random Forest ou entre eux avec les menus en bas de page.

Pour la clôture du 3 janvier 2023, le modèle utilise les 30 entrées disponibles ce jour-là pour prévoir le 4 janvier. Le rendement prévu est d’environ −0,1025 % et le rendement observé de +1,2380 %. Le signe est donc incorrect pour cette séance. L’onglet de comparaison évalue les 501 prévisions.

### Parcours d’une séance

Chaque point représente une valeur pour la date choisie. Survole-le ou ouvre les tables. Une entrée négative indique une valeur inférieure à sa moyenne sur Train, même si sa valeur brute est positive. Le réseau dispose de deux couches cachées. Dans la première, 30 neurones sur 64 sont actifs pour cette séance. Dans la seconde, 15 sur 32 le sont. Ces nombres peuvent changer avec la date.

### Calcul d’un neurone

Sélectionne une couche et un neurone. Multiplie chaque entrée par son poids, additionne les produits puis ajoute le biais. Dans une couche cachée, ReLU conserve la partie positive de cette somme. La couche de sortie reste linéaire. L’application multiplie sa valeur par l’écart-type des cibles de Train et ajoute leur moyenne pour retrouver un rendement. Les poids et les biais totalisent (30 + 1) × 64 + (64 + 1) × 32 + (32 + 1) × 1 = 4 097 paramètres.

### Perte par lot

Chaque point correspond à la MSE sur un lot de cibles standardisées avant la mise à jour par Adam. La boucle d’entraînement du D05 traite 38 lots de 32 séances puis 21 séances, soit 39 mises à jour sur une époque. Le module vérifie l’ordre de chaque lot. Un lot plus difficile peut provoquer un pic. La courbe ne mesure pas la généralisation sur Validation. Le modèle gelé conserve ses poids finaux sans historique par lot, donc cette courbe demande un réentraînement.

### Arrêt anticipé

Optuna a sélectionné les réglages sur cinq découpages chronologiques de Train. Dans chaque découpage, les dernières 15 % des observations d’entraînement ont servi à surveiller la MAE standardisée. Les meilleures époques étaient 1, 2, 1, 1 et 1. Leur médiane fixe à une époque l’entraînement final sur tout Train. Les 501 observations de validation servent à évaluer ce modèle. Les essais sont temporaires et ne modifient ni le D05 ni le backtest D06. Le jeu Test reste à l’écart.

## Contrôles

Les prévisions sont alignées sur les dates de décision et les dates cibles. L’écart absolu maximal toléré avec le D05 est de 0,00000001 en rendement décimal. Les calculs en virgule flottante peuvent légèrement varier selon la machine. La sortie obtenue en parcourant les couches est aussi comparée à la prédiction du modèle. Les exports CSV donnent les activations, les produits d’un neurone et les pertes par lot.

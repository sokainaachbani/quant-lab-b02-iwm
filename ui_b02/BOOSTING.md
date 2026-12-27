# D07 · Suivre les corrections du boosting

## Installation sur le projet B02

Ferme Streamlit avec Ctrl+C. Décompresse le ZIP à la racine du dépôt qui contient déjà D05 et D07 Arbres, à côté de app.py. Accepte le remplacement de ui_b02/laboratoire.py et ui_b02/vue_arbres.py. Si tu les as modifiés depuis D07 Arbres, conserve une copie pour fusionner tes changements. Utilise l’environnement Python du projet avec les dépendances du D05 et de Streamlit. La vérification a utilisé XGBoost 3.2.0 et scikit-learn 1.8.

```powershell
python -m pytest -q tests/test_d07_boosting.py
python -m streamlit run app.py
```

## Première démonstration

1. Dans **Modèles**, ouvre **Entraîner un modèle · Gradient Boosting ou XGBoost**. Garde Gradient Boosting, coche **Expliquer les hyperparamètres**, puis lance l’entraînement.
2. Dans **Corrections successives**, choisis la clôture du 3 janvier 2023 pour prévoir le 4 janvier. À l’étape 0, le modèle part de la moyenne des rendements cibles de Train. Le premier arbre ajoute environ −0,000073 point de pourcentage à +0,013666 %. La prévision passe à +0,013593 %. Après 400 arbres, elle vaut environ +0,015491 %.
3. Déplace le curseur. La courbe du haut donne la prévision cumulée. Les barres du bas donnent les corrections, taux d’apprentissage déjà inclus. Le curseur ne relance aucun entraînement. Les scores de comparaison portent toujours sur le modèle complet. Random Forest, sélectionné par défaut pour la comparaison, fait la moyenne des prévisions de ses 150 arbres.
4. Dans **Évolution de l’erreur**, suis la MAE ou la RMSE. Chaque panneau a sa propre échelle. Compare les valeurs de départ et de fin. Une baisse de l’erreur sur Train peut s’accompagner d’une hausse en validation.
5. Dans **Importance des variables**, affiche les 30 variables. Gradient Boosting mesure la réduction relative de l’erreur quadratique sur Train. XGBoost utilise le gain moyen normalisé par variable. Une importance ne donne ni le sens d’une variation ni sa probabilité.

Chaque vue propose un CSV. Les rendements, corrections et erreurs sont enregistrés en décimal. Les deux premiers exports comprennent une ligne initiale, puis une ligne par arbre.

## XGBoost et reproductibilité

- **Rejouer le modèle gelé** lit ui_b02/references/xgboost_b02.ubj, copie native extraite du modèle D05 fourni (models/optimized/xgboost.joblib). Le manifeste attendu, les variables et le nombre d’arbres sont contrôlés. Les 501 prévisions reproduisent la référence lors de la vérification.
- **Réentraîner sur Train** utilise le constructeur du projet et les réglages du manifeste. Dans l’environnement de vérification, l’écart maximal observé avec la référence est de 0,0541 point de pourcentage. La cause exacte reste indéterminée. Un avertissement apparaît si la différence dépasse 0,00000001 en rendement décimal. Les deux calculs peuvent être comparés dans les menus de la page.

Les deux entraînements utilisent les 1 237 observations de Train et 30 variables. Les paramètres choisis dans le D05 sont réutilisés sans relancer Optuna. Les 501 séances de validation servent à évaluer les prévisions. Le jeu Test reste à l’écart. Les essais restent en mémoire dans la session et ne modifient ni les fichiers du D05 ni le backtest D06.

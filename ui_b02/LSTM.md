# D07 · Comprendre le LSTM sur IWM

## Installation après la mise à jour MLP

Arrête Streamlit avec Ctrl+C. Extrais les dossiers ui_b02 et tests à la racine de quant-lab-b02-iwm, à côté de app.py. Le seul fichier existant à remplacer est ui_b02/laboratoire.py. Si tu l’as personnalisé, conserve ta version et ajoute les deux lignes concernant experience_lstm en suivant le même emplacement que dans la version fournie, juste après les lignes concernant experience_mlp.

Utilise l’environnement du D05 et du D07 avec PyTorch, NumPy, pandas, Streamlit, Plotly et pytest. La vérification a été faite sur CPU avec PyTorch 2.15.0+cpu. Conserve les modules Python, les données Train et Validation, les réglages optimisés et les prévisions de référence du projet à leurs emplacements habituels. L’archive contient uniquement la mise à jour de l’application.

```powershell
python -m pytest -q tests/test_d07_lstm.py
python -m streamlit run app.py
```

Dans Modèles, ouvre « Entraîner un modèle · LSTM », coche « Expliquer les hyperparamètres du LSTM » puis clique sur « Entraîner le LSTM ». Le modèle est réentraîné en mémoire sur CPU. Cette version ne charge aucun fichier lstm.pt. Elle laisse le D05 et le backtest D06 inchangés et ne lit pas le jeu Test.

## 1. Fenêtre de 20 séances

Sélectionne la décision du 3 janvier 2023 pour la séance du 4 janvier. La fenêtre va du 5 décembre 2022 au 3 janvier 2023 inclus. Chaque colonne représente une séance de cotation. Chaque ligne correspond à une des 30 variables IWM ou SPY. Une valeur standardisée négative situe la variable sous sa moyenne sur Train. Survole les cases pour consulter les valeurs.

La première prévision de validation utilise 19 séances antérieures et la séance de décision. Ces données sont connues à la clôture. Le rendement du 4 janvier sert uniquement à évaluer la prévision. Le modèle prévoit environ +0,1812 % et le rendement observé atteint +1,2380 %. Il trouve le bon sens de variation et sous-estime l’amplitude.

## 2. Mémoire et portes

Deux couches de 32 unités lisent la séquence. Chaque couche conserve sa propre mémoire. La sortie linéaire utilise le dernier état caché de la seconde couche. L’ensemble compte 16 673 paramètres.

Sur la première fenêtre, choisis la couche 1, l’unité 1 et l’étape 20. La porte d’oubli multiplie la mémoire précédente par environ 0,531. La porte d’entrée pondère la nouvelle valeur candidate. La mémoire devient environ −0,1483 + 0,0943 = −0,0540 avec ces valeurs arrondies. La porte de sortie multiplie la tangente hyperbolique de cette mémoire pour produire l’état caché, proche de −0,0293. Les portes prennent des valeurs entre 0 et 1. Elles ne mesurent aucune probabilité de hausse.

Déplace le curseur pour suivre cette unité au fil des séances. Le calcul des portes explique le modèle en mode évaluation. Pendant l’entraînement, le dropout désactive aléatoirement environ 7,15 % des valeurs transmises entre les deux couches. Il est désactivé pour prévoir.

## 3. Perte par lot

Les 1 237 lignes utilisables de Train fournissent 1 218 fenêtres complètes car il faut 19 séances de contexte avant la première décision. Chaque époque comprend 19 lots de 64 fenêtres et un dernier lot de 2. Deux époques donnent donc 40 mises à jour. La MSE est mesurée sur la cible standardisée avant chaque mise à jour. Les lots diffèrent, surtout le dernier. Un pic isolé ne suffit pas à conclure à un surapprentissage.

## 4. Arrêt anticipé

Les cinq découpages chronologiques internes à Train donnent les meilleures époques 1, 13, 1, 2 et 4. Leur médiane vaut 2. Le modèle final repart de zéro pour deux passages sur Train. Les 501 prévisions de validation 2023–2024 servent à évaluer le résultat.

## 5. Comparaison

Compare la MAE, la RMSE et les bonnes directions. Regarde aussi combien de fois chaque modèle prévoit une hausse. Sur les données de référence, le LSTM et Random Forest obtiennent 266 bonnes directions chacun, avec respectivement 481 et 251 hausses prévues. Leurs décisions peuvent donc différer fortement.

L’interface compare les prévisions à la référence D05 avec une tolérance de 0,00000001 en rendement décimal. Le résultat peut varier légèrement selon l’environnement. Tu peux exporter en CSV la fenêtre, les portes de l’unité, les pertes par lot et le tableau comparatif.

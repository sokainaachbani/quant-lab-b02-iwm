# D07 · Le GRU et le LSTM sur IWM

## Installation après le LSTM

Arrête Streamlit avec Ctrl+C. Extrais les dossiers ui_b02 et tests à la racine du projet quant-lab-b02-iwm, à côté de app.py. Le seul fichier existant à remplacer est ui_b02/laboratoire.py. Si tu l’as personnalisé, conserve tes modifications et ajoute les deux lignes qui contiennent experience_gru, juste après les lignes correspondantes du LSTM.

Réutilise l’environnement Python du D05 et du D07. Il faut notamment PyTorch, NumPy, pandas, Streamlit, Plotly et pytest. Garde les modules du D05, les données Train et Validation, le manifeste, les réglages Optuna et les prévisions du projet dans leurs emplacements habituels. Cette mise à jour contient uniquement les fichiers de l’interface et ses tests.

```powershell
python -m pytest -q tests/test_d07_gru.py
python -m streamlit run app.py
```

Dans Modèles, ouvre « Entraîner un modèle · GRU ». Coche « Expliquer les hyperparamètres du GRU » et clique sur « Entraîner le GRU ». L’application réentraîne le réseau sur CPU, conserve l’essai en mémoire et compare ses 501 prévisions à la référence du D05. Elle ne charge aucun fichier gru.pt. La tolérance vaut 0,00000001 en rendement décimal. Les calculs peuvent varier légèrement d’une machine à l’autre. Le D05 et le backtest D06 restent inchangés. Le module ne lit pas le jeu Test.

## 1. Fenêtre de 30 séances

Pour la décision du 3 janvier 2023, le réseau lit les 30 séances du 18 novembre 2022 au 3 janvier 2023 inclus. La couleur de chaque case situe la variable par rapport à sa moyenne sur Train. Survole une case pour voir sa valeur brute. Les 29 séances antérieures fournissent le contexte déjà disponible à la clôture. Seul le rendement du 4 janvier est à prévoir.

Chaque couche contient 32 unités. Pour les mêmes dimensions, le GRU calcule trois groupes de valeurs par unité, contre quatre pour le LSTM. La première couche compte 3 × 32 × (30 + 32 + 2) = 6 144 paramètres, la seconde 6 336 et la sortie linéaire 33. Le total atteint 12 513, contre 16 673 pour le LSTM. Les mêmes poids sont réutilisés à chaque séance.

## 2. Portes et état caché

Sélectionne la couche 1, l’unité 1 et l’étape 30. Avec les poids de l’essai vérifié sur CPU, la porte de réinitialisation r vaut environ 0,5238. Elle pondère la contribution de l’état précédent après la transformation linéaire qui inclut son biais. La valeur candidate vaut environ tanh(0,25581 + 0,5238 × 0,08037) = 0,28940.

La porte de mise à jour z vaut environ 0,5772. Selon la convention du GRU de PyTorch, l’état précédent reçoit le poids z et la candidate reçoit le poids 1 − z. L’unité transmet donc environ 0,5772 × (−0,36119) + 0,4228 × 0,28940 = −0,08612. Cet état interne est une entrée de la seconde couche. La prévision finale combine les 32 derniers états de cette seconde couche.

Reviens à l’étape 1 pour observer un état précédent nul. La fenêtre repart de zéro. La porte r peut tout de même agir sur le biais récurrent. Les valeurs des portes ne représentent aucune probabilité de hausse.

## 3. Perte par lot

Les 1 237 lignes exploitables de Train donnent 1 208 fenêtres complètes. Chaque époque parcourt 9 lots de 128 fenêtres et un dernier de 56, soit 80 mises à jour en 8 époques. Le curseur indique quels lots détailler à droite. La courbe de gauche pondère la MSE de chaque lot par son nombre de fenêtres. Les cibles sont standardisées et chaque mesure précède la mise à jour par Adam.

## 4. Arrêt anticipé

Les cinq découpages chronologiques internes à Train ont retenu les époques 27, 16, 1, 6 et 8. La médiane vaut 8. Le modèle final repart de zéro pour huit passages sur Train. Le dropout de 39,42 % s’applique pendant l’entraînement entre les couches et avant la sortie. Il est désactivé pour les prévisions.

## 5. Comparaison

Le tableau compare l’essai GRU aux prévisions enregistrées du LSTM, du MLP et de Random Forest. Les barres divisent les hausses trouvées par les 262 hausses réelles et les baisses trouvées par les 239 baisses réelles. Le score équilibré est la moyenne de ces deux taux. Le tableau du bas de la page permet aussi de comparer deux essais locaux si les deux sont présents.

Sur la validation 2023–2024, le GRU reconnaît 126 hausses et 123 baisses. Le LSTM reconnaît 254 hausses et 12 baisses. Le GRU trouve donc 111 baisses de plus, mais perd 128 hausses et compte 17 directions correctes de moins. Ces chiffres décrivent les prévisions. La rentabilité après frais relève du backtest.

Quatre exports CSV permettent d’examiner la fenêtre standardisée, les calculs des portes, les pertes des 80 lots et les résultats comparatifs.

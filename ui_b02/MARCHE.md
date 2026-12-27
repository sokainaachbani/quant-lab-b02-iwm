# D07 · Étape 4 · Marché

Ce complément se place à la racine du projet après la première version de Quant Lab. Il remplace les versions initiales de `app.py` et `ui_b02/marche.py`. En cas de modifications personnelles, comparer ces deux fichiers avant de fusionner. Les autres pages restent sur les résultats de validation.

## Découvrir la page

1. Lancer `python -m streamlit run app.py`. Dans Marché, choisir **Train · 2018–2022** dans le menu latéral. L’option apparaît si le fichier `data/processed/econometric_splits/train.csv` est présent. Validation reste disponible par défaut.
2. Choisir **IWM** puis **Clôture ajustée**. La moyenne mobile à 20 séances lisse les fluctuations. Elle utilise uniquement les 20 dernières clôtures disponibles au jour considéré, y compris celle du jour. Les 19 premières séances de l’échantillon n’ont donc pas de moyenne à 20 jours. Une plage réduite peut utiliser les séances antérieures du même échantillon.
3. Choisir **Rendements**. Avec 1 257 séances Train, l’histogramme regroupe 1 256 variations simples entre clôtures. La vue Modèles utilise les rendements logarithmiques du D05.
4. Ouvrir **Données, qualité et export**. Dans le fichier Train de référence, examiner les baisses des 12 et 16 mars 2020 ainsi que le faible volume du 30 juillet 2019. Un signalement invite à vérifier la source. Il ne déclenche aucune suppression. Les seuils de 10 % et de 1 % de la médiane sont des choix exploratoires.
5. Revenir à **Validation**. On retrouve 502 séances et une clôture finale IWM de 217,03 USD.

## Vérifier les données

La fonction `verifier_cours` dans `ui_b02/donnees_marche.py` vérifie les dates, la présence et la cohérence des prix et des volumes des deux ETF. Elle ne vérifie pas le calendrier officiel des jours fériés. L’horodatage d’acquisition initial provient de `data/raw/metadata.json` si disponible.

**Relire les CSV** vide le cache local. **Vérifier en ligne** utilise yfinance sur demande pour comparer les dates et les clôtures de la plage affichée. Les séances téléchargées doivent correspondre exactement à celles de la sélection. Les cours ajustés peuvent évoluer lors de révisions. Le résultat est une copie en mémoire exportable en CSV horodaté UTC. Cette copie ne remplace ni les graphiques locaux, ni les données gelées du D06. Aucune requête n’est effectuée au démarrage. Aucun chargement du fichier Test.

## Tests

Exécuter à partir du dossier qui contient app.py.

```powershell
python -m pytest -q tests/test_d07_marche.py
python -m ui_b02.verifier
```

Les neuf tests ciblés utilisent les données locales et simulent le téléchargement sans réseau. En l’absence de train.csv, le test Train est ignoré. Pour essayer le bouton en ligne, il faut yfinance et un accès à Yahoo Finance. Le mode démo fonctionne sans cette connexion.

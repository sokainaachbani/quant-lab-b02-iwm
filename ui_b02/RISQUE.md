# Risque · Quant Lab B02

Cette extension s’applique à la version du D07 avec les trois onglets de Modèles. Elle utilise les dépendances et les CSV déjà présents. Le module de risque lit les prévisions du D06 et recalcule la volatilité historique à partir des cours.

## Installation sous Windows

1. Arrêter Streamlit avec Ctrl+C. Si vous avez personnalisé `ui_b02/validation.py`, conserver vos modifications et fusionner la mise à jour de la fonction de risque. C’est le seul fichier existant remplacé.
2. Extraire les dossiers `ui_b02` et `tests` au niveau de `app.py` en les fusionnant avec les dossiers existants.
3. Dans l’environnement virtuel du projet, lancer ces commandes depuis la racine.

```powershell
python -m pytest -q tests/test_d07_risque.py
python -m ui_b02.verifier
python -m streamlit run app.py
```

## Démonstration en trois temps

1. **VaR et ES**. Comparer les seuils à 95 % et à 99 %. Sur les 501 réalisations, les pertes dépassent strictement la VaR 21 et 6 fois. La perte est l’opposé du rendement logarithmique d’IWM. Chaque séance est comparée à son propre seuil. Le journal permet d’exporter les dépassements ou les 501 réalisations.
2. **Calcul pas à pas**. Ouvrir le raccourci sous le graphique. À la clôture du 18 décembre 2024, le rendement de −4,5282 % vient d’être observé. Cliquer sur « Préc. » pour retrouver ce qui était connu le 17, puis sur « Suiv. » pour inclure la baisse. Avec 20 séances, la volatilité historique passe de 0,9102 % à 1,3564 %. Ouvrir le tableau pour refaire le calcul.
3. **Volatilité glissante**. Comparer 5 et 20 séances sur la même date. Le trait marque la date de décision. La courbe GARCH est placée au jour de la décision et vise la séance suivante. Dans « VaR et ES », les points sont placés au jour de la réalisation. Les fenêtres proposées sont des outils d’exploration. La fenêtre de 60 séances est ajoutée pour la comparaison et ne modifie aucune entrée des modèles.

## Refaire le calcul sur une fenêtre

Pour chaque clôture ajustée, prendre le logarithme naturel du rapport entre le cours et la clôture précédente. Il faut donc 21 cours pour 20 rendements. Calculer la moyenne des 20 rendements, puis additionner les carrés des écarts à cette moyenne. Diviser par 19 pour obtenir la variance d’échantillon. La racine carrée donne la volatilité journalière. Multiplier par 100 pour l’afficher en pourcentage. La variance et les exports utilisent les rendements décimaux.

## Sources et contrôles

- `data/processed/econometric_splits/train.csv` fournit les 60 dernières clôtures de 2022 pour initialiser les fenêtres.
- `data/processed/econometric_splits/validation.csv` contient 502 clôtures et permet de vérifier 501 décisions suivies d’une réalisation.
- `reports/risk_ml/B02_RF_GARCH_validation.csv` fournit les prévisions de référence et la série IWM_Vol_20. L’écart absolu toléré pour le contrôle de cette série est de 10⁻¹⁰ en décimal.

Les calculs se trouvent dans `ui_b02/volatilite.py` et l’interface dans `ui_b02/vue_risque.py`. Aucun réentraînement, aucune lecture du jeu Test et aucune écriture dans les rapports du D06. Les chiffres décrivent IWM. Les résultats du portefeuille figurent dans Backtest.

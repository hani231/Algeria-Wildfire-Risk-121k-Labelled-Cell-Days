# Données brutes

`dataset.csv` est le fichier brut unique du projet (121 869 lignes, 37 colonnes, 45,5 Mo), tel que publié sur Kaggle : [Algeria Wildfire Risk – 121k labelled cell-days](https://www.kaggle.com/datasets/abdelmaleknedjar/algeria-wildfire-risk-121k-labelled-cell-days) (CC BY 4.0). Il est versionné sous 100 Mo ; aucun téléchargement n'est nécessaire.

Son empreinte SHA-256 (`cc260f95…7ecc26`) est enregistrée dans `config/protocole.json` et vérifiée avant chaque entraînement et avant l'évaluation finale. Le fichier ne doit pas être modifié : les exports nettoyés sont écrits dans `data/processed/`. [Sources et attributions](../../docs/SOURCES.md)

Jusqu'au 1er décembre 2026, ce fichier se trouvait dans `Dataset/` ; les lots de résultats antérieurs citent encore ce chemin dans leur provenance.

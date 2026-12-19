# Notebooks

Les notebooks se lisent dans l’ordre du pipeline. Ils sont exécutés et leurs sorties versionnées ; `tests/test_notebooks.py` vérifie qu’ils s’exécutent sans erreur et que les notebooks de modélisation n’ajustent rien sur 2025.

| Ordre | Notebook | Question traitée | Auteur principal |
|---|---|---|---|
| 1 | [01_eda_and_cleaning](01_eda_and_cleaning.ipynb) | Que contient le jeu de données, quelles valeurs manquantes ou aberrantes, quelles distributions et corrélations ? | SIAD03 |
| 2 | [02_preprocessing_encoding](02_preprocessing_encoding.ipynb) | Quelles colonnes fuient la cible, comment imputer, normaliser et encoder sans fuite, comment construire les plis K-Fold ? | SIAD03 |
| 3 | [03_model_training_evaluation](03_model_training_evaluation.ipynb) | Quel gain apporte l’optimisation K-Fold des six modèles, quelles erreurs restent, que donne la décision gelée sur 2025 ? | SIAD03 |
| 3 bis | [03_zeror_naive_bayes](03_zeror_naive_bayes.ipynb) | Expérience historique : Zero-R et Naïve Bayes expliqués pas à pas | SIAD03 |
| 4 | [04_knn](04_knn.ipynb) | Lot secondaire : K-NN, choix de k par K-Fold (corrigé par SIAD03 d’après le travail d’IASD12) | IASD12, SIAD03 |
| 4 bis | [acp](acp.ipynb) | Lot secondaire : variance de l’ACP sur le train et K-NN réduit, choix par K-Fold (corrigé par SIAD03 d’après le travail d’IASD12) | IASD12, SIAD03 |

Exécution locale, depuis la racine et dans le venv du projet :

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_encoding.ipynb
```

Les notebooks 04_knn et acp lisent `results/knn_acp_kfold/` (`python -m src.knn_acp_kfold --output …`) : 24 variables du protocole, `Pipeline` ajusté dans chaque pli du train, 2025 jamais chargé. Leur version d’origine (25 entrées dont `ndvi_normal`, 2025 transformé) reste dans l’historique Git (`git show 39531eb:notebooks/acp.ipynb`). Les modèles qu’elle avait sauvegardés (`models/imputer.joblib`, `scaler.joblib`, `pca_95.joblib`, `knn_pca_95.joblib`), ajustés sur ces 25 entrées, ont été retirés du dépôt : aucun code ne les chargeait, et ils restent récupérables par `git show 39531eb:models/<fichier>`. Le notebook 01 réécrit les exports de `data/processed/` : l’exécuter dans un clone de travail.

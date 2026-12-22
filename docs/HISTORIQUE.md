# Historique et expériences complémentaires

Ce document regroupe les lots antérieurs à la validation K-Fold et les expériences secondaires, déplacés du README pour le garder centré sur le livrable. Rien n’a été supprimé : les dossiers cités restent versionnés et testés. [Retour au README](../README.md)

## Premier benchmark chronologique (conservé)

Le premier lot (`results/benchmark_final/`) utilisait cinq validations annuelles 2019–2023 apprenant sur les années antérieures et 3 à 14 réglages par modèle (un seul pour Zero-R).

| Modèle obligatoire | F1 CV moyen | F1 2024 à 0,50 | ROC-AUC 2024 | AP 2024 |
|---|---:|---:|---:|---:|
| Zero-R | 0,000 | 0,000 | 0,500 | 0,076 |
| GaussianNB | 0,410 | 0,174 | 0,631 | 0,122 |
| Arbre | 0,425 | 0,160 | 0,608 | 0,100 |
| Random Forest | 0,430 | 0,167 | 0,615 | 0,104 |
| K-NN | 0,386 | 0,126 | 0,601 | 0,098 |
| SVM | 0,412 | 0,123 | 0,630 | 0,120 |

## Expériences complémentaires

### Reproduction

Après activation du venv, depuis la racine, employer des dossiers de sortie neufs pour les expériences. Les commandes ci-dessous écrivent les calculs de développement sous `results/local_runs/` pour permettre la comparaison avec les tables publiées.

```bash
python -m src.audit_data --output results/local_runs/audit
python -m src.statistical_analysis --output results/local_runs/statistiques
python -m src.models --output results/local_runs/benchmark
python -m src.feature_comparison --output results/local_runs/benchmark/ablation_train.csv
python -m src.development_profiles --output results/local_runs/profils
```

Pour examiner le test final, lire le [résultat déjà publié](../results/test_final/result.json). Les tests automatiques vérifient sa cohérence avec les prédictions archivées. Pour reconstruire le PDF dans une copie de travail, lancer `PANDOC_PDF_ENGINE=weasyprint python -m src.build_report` (page de garde, sommaire et chapitres numérotés), puis `python -m src.build_report --verify` pour comparer les 32 tableaux calculés au PDF. Sans cette variable, Pandoc utilise XeLaTeX. Le gabarit Markdown accepte des tableaux injectés depuis les CSV et la figure ROC/PR est régénérée à partir des scores. Les versions du lot et les temps sont inclus dans le manifeste et les CSV. L’installation locale de l’app se limite aux dépendances Python.

### Expériences complémentaires et vérification

Après le gel, l’expérience de taille conserve les réglages du benchmark et mesure trois tirages par taille sur 2024. Le CSV comporte le F1 au seuil 0,50 et les temps de calcul. Le résultat de chaque tirage est accessible dans [le tableau complet](../results/post_freeze/size_2024/learning_curves.csv).

```bash
python -m src.learning_curves --output results/local_runs/size_2024
```

Le PDF livré a été produit avec Pandoc et WeasyPrint. Pour contrôler le PDF existant, installer Poppler (commande `pdftotext`) et lancer `python -m src.build_report --verify` depuis la racine. Pour utiliser ce moteur, installer `weasyprint==70.0` avec ses dépendances système et définir la variable d’environnement `PANDOC_PDF_ENGINE` à `weasyprint` avant de lancer `python -m src.build_report`. Le moteur par défaut reste XeLaTeX.

Le brut unique est `data/raw/dataset.csv`. Le notebook 01 exécute le nettoyage et écrit les exports historiques. Pour l’exécuter sans écraser ses propres exports, utiliser un clone de travail. Le notebook 02 documente fuites, valeurs manquantes, extrêmes, normalisation, encodage et plis K-Fold. Le notebook 03_model_training_evaluation analyse le lot K-Fold, les erreurs et le test 2025. Le notebook 03_zeror_naive_bayes reproduit l’expérience historique distincte.

### Organisation des lots historiques

| Emplacement ou contribution | Contenu |
|---|---|
| src/preprocessing.py, src/models.py | Contrat commun, plis et recherches |
| src/app.py, src/ui/, src/eda_view.py | Neuf espaces Streamlit et services |
| notebooks/, src/siad03_nb/, src/siad03_extensions/ | Lots de développement historiques et analyses complémentaires |
| results/benchmark_final/, results/test_final/ | Lots actifs des six modèles et décision gelée |
| results/boosting/ | Benchmark complémentaire XGBoost et AdaBoost (`ColumnTransformer`, validation 2024) |
| models/, results/protocole_propose.json | Pipelines et paramètres historiques conservés pour traçabilité |

Le plan de démarrage est conservé dans une version publique anonymisée. Les contributions se vérifient par commit. Les documents des premiers lots décrivent leur état à la date de rédaction. [Plan initial](Plan_initial_equipe.pdf)

Les variantes complémentaires isolent certains effets du nombre de voisins, de la pondération, de la profondeur, de l’élagage, du nombre d’arbres ou du noyau. Elles utilisent les cinq plis du train et laissent le modèle publié inchangé. GaussianNB dispose déjà de 14 valeurs de lissage dans le benchmark. Reproduction dans un dossier neuf :

```bash
python -m src.parameter_sensitivity --output results/local_runs/parameters
```

![F1 de validation 2024 selon la taille d’apprentissage, trois tirages par modèle](../results/post_freeze/size_2024/learning_curves.png)

À 6 000 puis 12 000 lignes, le F1 moyen de K-NN reste voisin de 0,128. Pour SVM, les trois moyennes se situent entre 0,119 et 0,123. Sur cette saison et au seuil de 0,50, augmenter la taille dans la plage étudiée ne garantit donc pas un gain.

Sur les cinq saisons internes, retirer la pondération des classes de la forêt fait passer son F1 moyen de 0,4305 à 0,3927. Passer de 32 à 48 arbres le porte à 0,4317. Ces comparaisons dépendent des autres réglages maintenus constants. [Scores par pli et paramètres modifiés](../results/post_freeze/parameters)

### Réévaluation du 24 novembre

À cette date, le benchmark actif était encore le premier lot : 24 entrées, validations chronologiques et SVM linéaire gelé. La réévaluation ajoute un diagnostic classique KFold à cinq plis sur 2012–2023. Les scores d’apprentissage et de validation complémentaires sont comparés aux mêmes hyperparamètres gelés. Reproduire le diagnostic dans un répertoire neuf :

```bash
python -m src.kfold_diagnostic --output results/local_runs/diagnostic_kfold
```

IASD12 a ajouté les notebooks 04_knn et acp, le résumé K-NN et quatre modèles sauvegardés avec scikit-learn 1.9.0. Dans leur version d’origine, ces notebooks emploient 25 entrées dont `ndvi_normal` et transforment la partition 2025 ; avec 12 composantes et 2 001 voisins, leur Average Precision sur 2024 était 0,105225. Depuis décembre 2026, ils lisent le lot corrigé `results/knn_acp_kfold/` (24 variables, `Pipeline` par pli, k et ACP choisis par K-Fold, 2025 jamais chargé). Les quatre modèles, qu’aucun code ne chargeait, ont été retirés du dépôt et restent récupérables par `git show 39531eb:models/<fichier>`. [Notebooks](../notebooks/README.md) · [Rapport collectif](Rapport_MiniProject.pdf)

### Reproduire le diagnostic des alertes

Depuis la racine, la commande suivante lit les scores SVM de validation déjà publiés et écrit trois CSV dans un dossier neuf. Elle reproduit les effectifs aux trois seuils du protocole, les erreurs mensuelles au seuil gelé et la fiabilité par tranche de score. Par défaut, elle décrit la décision retenue (SVM polynomial, lot K-Fold).

```bash
python -m src.validation_alerts --output results/local_runs/alertes_2024
python -m src.validation_alerts --output results/local_runs/alertes_2024_premiere --lot results/benchmark_final  # première décision
```

Dans **Model Arena → Alertes du modèle retenu (2024)**, comparer les lignes 0,20 et 0,35 : le seuil bas retrouve 220 détections de plus au prix de 2 059 fausses alertes supplémentaires (F1 0,178 contre 0,165). Pour la première décision, le même passage ajoutait 216 détections et 2 216 fausses alertes. Dans **Prediction Studio → Fichier CSV**, télécharger l’exemple, saisir jusqu’à 1 000 cellules-jours puis exporter les classes et scores. [Mode d’emploi et unités](INTERFACE.md)

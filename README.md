# Wildfire Atlas — classification des détections d’incendie en Algérie

Mini-projet de fouille de données (parcours A : classification supervisée). Six classifieurs du cours sont comparés pour distinguer les cellules-jours avec et sans détection satellitaire d’incendie, puis exposés dans une application Streamlit.

[Rapport PDF](docs/Rapport_MiniProject.pdf) · [Source éditable](docs/Rapport_MiniProject.md) · [Guide de l’interface](docs/INTERFACE.md) · [Conformité au cahier des charges](docs/MATRICE_CONFORMITE.csv) · [Notebooks](notebooks/)

## 1. Présentation, objectifs et données

**Contexte.** Les feux de forêt de l’été algérien menacent forêts, cultures et habitations. On cherche à savoir dans quelle mesure la météo du jour, son historique récent, les indices du système canadien FWI et la végétation (NDVI) distinguent une cellule de 0,1° où un feu a été détecté d’une cellule-jour sans détection.

**Objectifs scientifiques.** (1) Nettoyer et explorer un jeu de données réel sans fuite d’information ; (2) tester statistiquement les associations entre variables et détections ; (3) implémenter, optimiser par validation croisée K-Fold (K = 5) et comparer Zero-R, K-NN, arbre de décision, Random Forest, Naïve Bayes et SVM ; (4) évaluer la règle retenue une seule fois sur une saison tenue à l’écart. **Objectif applicatif.** Une application qui explore les données, compare les modèles et classe une cellule-jour saisie à la main ou par fichier CSV, avec une probabilité.

**Données.** [Algeria Wildfire Risk – 121k labelled cell-days](https://www.kaggle.com/datasets/abdelmaleknedjar/algeria-wildfire-risk-121k-labelled-cell-days) (CC BY 4.0 ; météo Open-Meteo/ERA5-Land, détections NASA FIRMS VIIRS, NDVI MODIS). Le brut versionné `data/raw/dataset.csv` (45,5 Mo) compte **121 869 lignes, 37 attributs et 1 423 cellules**, de juin à octobre 2012–2025 ; il dépasse donc les minimums de 10 000 lignes et 10 attributs. La cible `label` vaut 1 si une détection répond aux critères du producteur ; les négatifs sont échantillonnés par le producteur, ce qui limite l’interprétation à une classification rétrospective. [Dictionnaire](docs/dictionnaire_colonnes.md) · [Sources et attributions](docs/SOURCES.md)

**Protocole (non négociable).**

| Partition | Années | Lignes | Positifs | Usage |
|---|---|---:|---:|---|
| Entraînement | 2012–2023 | 104 979 | 27,2 % | Recherche d’hyperparamètres par K-Fold (K = 5) |
| Validation | 2024 | 8 423 | 7,6 % | Comparaison des modèles et choix du seuil |
| Test | 2025 | 8 467 | 13,3 % | Une évaluation, après gel de la décision dans Git |

- `split`, `sample_kind`, `n_detections` et `max_frp` ne sont jamais des prédicteurs (les trois derniers reproduisent la cible à 100 %) ; dates, coordonnées, identifiants, `days_since_last_fire`, `ndvi_normal` et `ndvi_anomaly` sont aussi exclus. 24 prédicteurs numériques restent (`config/protocole.json`).
- Imputation, mise à l’échelle et discrétisation sont des étapes de `Pipeline` scikit-learn, réapprises dans chaque pli : aucune statistique de 2024 ou 2025 n’influence l’apprentissage.

## 2. Installation, exécution locale et accès aux données

Prérequis : Python 3.12 et Git. Toutes les données nécessaires sont dans le dépôt (aucun téléchargement externe).

```bash
git clone https://github.com/hani231/Algeria-Wildfire-Risk-121k-Labelled-Cell-Days.git
cd Algeria-Wildfire-Risk-121k-Labelled-Cell-Days
python3.12 -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q                # environ 1 minute
python -m streamlit run src/app.py # ouvrir l’adresse locale affichée
```

Sous Windows, définir `$env:PYTHONUTF8 = "1"` avant les commandes. Versions testées : scikit-learn 1.8.0, Streamlit 1.51.0, SHAP 0.54.1 (`requirements.txt`). Pas de déploiement en ligne.

**Parcours conseillé dans l’application.** *Data Explorer* (statistiques descriptives, valeurs manquantes, histogrammes/KDE, fréquences catégorielles, corrélations, filtres interactifs) → *Scientific Insights → Tests statistiques* → *Model Arena → Optimisation K-Fold (K = 5)* (avant/après, tableau multicritère, ROC, précision-rappel, matrice de confusion à seuil réglable, importance par permutation et règles d’arbre) → *Prediction Studio* (formulaire de 24 mesures ou CSV, classe et probabilité ; le SVM gelé « SVM · K-Fold » est proposé par défaut ; les autres pipelines « · K-Fold » gardent leur seuil 2024) → *Explainability* (SHAP).

![Command Center de Wildfire Atlas](docs/interface-bureau.png)

**Reproduire les résultats** (dossiers de sortie neufs, la commande refuse d’écraser) :

```bash
python -m src.statistical_tests data   --output results/local_runs/stats_data
python -m src.optimisation             --output results/local_runs/kfold   # ≈ 1 h 30 sur 4 cœurs
python -m src.boosting_benchmark        --output results/local_runs/boosting  # XGBoost et AdaBoost, ≈ 4 min
python -m src.statistical_tests models --output results/local_runs/stats_models --lot results/local_runs/kfold
python -m src.optimisation_figures                                          # figures/optimisation/
PANDOC_PDF_ENGINE=weasyprint python -m src.build_report                     # rapport (Pandoc + weasyprint==70.0)
python -m src.build_report --verify                                         # contrôle des tableaux du PDF
```

`src/final_evaluation_kfold.py` n’ouvre 2025 que si `results/optimisation_kfold/decision.json` est identique à sa version commitée et si les empreintes du modèle, du protocole et du brut sont inchangées ; son résultat est déjà publié dans `results/test_final_kfold/`.

| Dossier | Contenu |
|---|---|
| `data/` | Brut unique `data/raw/dataset.csv` et exports nettoyés (`data/processed/`) |
| `notebooks/` | 01 EDA et nettoyage · 02 prétraitement, fuites, normalisation, encodage · 03 entraînement, optimisation et évaluation · lots complémentaires |
| `src/` | `app.py` (entrée Streamlit), `preprocessing.py`, `models.py`, `optimisation.py`, `statistical_tests.py`, `final_evaluation_kfold.py`, `ui/` |
| `results/` | `optimisation_kfold/` (lot K-Fold), `statistical_tests/`, `test_final_kfold/`, `benchmark_final/` et `test_final/` (premier benchmark chronologique) |
| `docs/` | Rapport PDF et source Markdown, guides, audits |
| `tests/` | Tests pytest exécutés par GitHub Actions sous Ubuntu et Windows |

## 3. Rôles des membres et matrice des contributions

Conformément à la règle d’anonymat, seuls les codes étudiants figurent ici. Les contributions se vérifient dans l’historique Git et les Pull Requests.

| Membre | Responsabilités |
|---|---|
| SIAD03 | Audit et nettoyage, EDA, tests statistiques, Zero-R et Naïve Bayes, application Streamlit, intégration du benchmark ; optimisation K-Fold des six modèles, notebooks 02–03, rapport et README (branche `feature/major-project-improvements`, avec assistance de développement). |
| IASD17 | Arbre de décision historique (d8d06a9) ; tranches de score, studio par lot et page SHAP globale et individuelle (4bea315 à 56c9285) ; benchmark complémentaire XGBoost/AdaBoost avec `ColumnTransformer` (branche `feature/iasd17-boosting`, décembre 2026). [Contribution](docs/CONTRIBUTION_IASD17.md) |
| Responsable du dépôt collectif (code à confirmer) | Dépôt, cadrage initial et lot K-NN/ACP (39531eb : deux notebooks, résumé, quatre objets scikit-learn 1.9.0). |

**Matrice des contributions** (● responsable principal, ○ contribution ; établie à partir des fichiers modifiés dans l’historique Git).

| Tâche | SIAD03 | IASD17 | Responsable du dépôt |
|---|:---:|:---:|:---:|
| Dépôt, cadrage, import des données | ○ | | ● |
| Audit, nettoyage et EDA | ● | | ○ |
| Tests statistiques | ● | | |
| Zero-R et Naïve Bayes | ● | | |
| Arbre de décision | ○ | ● | |
| K-NN et ACP (lot secondaire) | ○ | | ● |
| Optimisation K-Fold des six modèles, gel et test 2025 | ● | | |
| Interprétation (permutation, règles d’arbre) | ● | | |
| Explicabilité SHAP, tranches de score, prédiction par lot | ○ | ● | |
| Application Streamlit | ● | ○ | ○ |
| Tests pytest et intégration continue | ● | ○ | |
| Rapport, notebooks et README | ● | ○ | ○ |

Le plan de démarrage est conservé dans une [version anonymisée](docs/Plan_initial_equipe.pdf).

## 4. Résultats clés et synthèse

### Optimisation K-Fold (K = 5) et comparaison des six modèles

Recherche sur le train par `StratifiedGroupKFold` (5 plis, années entières par pli) : **GridSearchCV** pour K-NN (72 candidats), arbre (216), SVM (44), Naïve Bayes (19) et **RandomizedSearchCV** pour Random Forest (20 tirages parmi 576), soit 1 860 ajustements. Critère : Average Precision (aire précision-rappel), car la prévalence varie de 13 % à 43 % selon les années du train et un F1 à seuil fixe en dépendrait.

| Modèle | Réglage retenu | AP CV défaut → optimisé | ROC-AUC CV | AP 2024 | F1 2024 (seuil) | AP 2025 | F1 2025 |
|---|---|---:|---:|---:|---:|---:|---:|
| Zero-R | classe majoritaire | 0,270 → 0,270 | 0,500 | 0,076 | 0,142 (0,25) | 0,133 | 0,234 |
| Naïve Bayes | CategoricalNB, 20 quantiles, α = 0,1 | 0,404 → 0,436 | 0,703 | 0,107 | 0,176 (0,75) | 0,174 | 0,256 |
| Arbre | Gini, profondeur 16, ≥ 200/feuille, ccp_alpha 10⁻⁴ | 0,314 → 0,496 | 0,734 | 0,103 | 0,177 (0,40) | 0,169 | 0,278 |
| Random Forest | 200 arbres, entropie, profondeur 16 | 0,516 → 0,540 | 0,758 | 0,105 | 0,182 (0,40) | 0,179 | 0,276 |
| K-NN | K = 201, euclidienne, pondéré, Min-Max | 0,401 → 0,527 | 0,752 | 0,103 | 0,179 (0,20) | 0,172 | 0,279 |
| **SVM** | **polynomial degré 2, C = 1, Yeo-Johnson** | 0,500 → 0,520 | 0,749 | **0,112** | 0,178 (0,20) | **0,187** | 0,277 |

Toutes les métriques (accuracy, précision, rappel, F1, F1 macro et pondéré, ROC-AUC, PR-AUC, MCC, Brier) et les matrices de confusion sont dans [`results/optimisation_kfold/validation_2024.csv`](results/optimisation_kfold/validation_2024.csv) et [`results/test_final_kfold/all_models.csv`](results/test_final_kfold/all_models.csv) ; les courbes dans [`figures/optimisation/`](figures/optimisation/).

**Décision.** Règle fixée avant lecture de 2025 : AP 2024 maximale, puis seuil de F1 2024 maximal. Le SVM polynomial au seuil 0,20 a été gelé au commit `cf9d095`. **Sur 2025 (ouvert une fois) : précision 0,173, rappel 0,692, F1 0,277, ROC-AUC 0,632, AP 0,187** ; 776 des 1 122 détections retrouvées, 3 708 fausses alertes. La première décision (SVM linéaire, gel `ece0598`) obtenait 0,158 / 0,802 / 0,263 / 0,610 / 0,178 avec 4 814 fausses alertes. Le gain est réel mais modeste : la discrimination reste faible (ROC-AUC ≈ 0,63) car l’allumage dépend de facteurs absents des données (activité humaine).

**Pourquoi ces choix d’optimisation.** Les espaces suivent les notions du cours : K, distance et normalisation pour K-NN ; Gini/entropie, profondeur et élagage (pré- et coût-complexité) pour l’arbre ; nombre d’arbres et de variables par nœud pour la forêt ; variante gaussienne (± Yeo-Johnson, justifiée par Shapiro–Wilk) ou catégorielle avec lissage de Laplace pour Naïve Bayes ; noyaux linéaire/RBF/polynomial, C et γ pour le SVM. Le gain est fort là où le défaut surapprend (arbre : AP apprentissage 1,00 contre 0,31 en contrôle) ou sous-lisse (K-NN, K = 5). Limites : K = 201 est en bord de grille ; l’AP 2024 de Naïve Bayes recule après réglage (0,120 → 0,107), non corrigé pour ne pas sélectionner sur 2024.

### Tests statistiques (train 2012–2023)

| Test | Pourquoi ce test | Résultat principal |
|---|---|---|
| Shapiro–Wilk | Vérifier la normalité avant un test t/ANOVA | 40/48 combinaisons non normales → tests de rang |
| Mann–Whitney U + r bisérial | 2 groupes indépendants, distributions non normales | Effets moyens : VPD (0,36), FFMC, FWI, humidité (−0,34), température (0,34) ; vent négligeable |
| Khi-deux + V de Cramér | Indépendance de deux variables qualitatives | Mois × label V = 0,27 ; quartile FWI × label V = 0,27 (9,5 % → 40,9 % de détections) |
| Spearman | Relations monotones, robustes aux extrêmes | 10 paires avec ρ ≥ 0,9 en valeur absolue (DMC/BUI, ISI/FWI) : redondance contraire à l’hypothèse de Naïve Bayes |
| Test des signes apparié (cellule × année) | Réduire la pseudo-réplication | 12/12 années : +3,1 °C et −10,1 points d’humidité les jours positifs, p Holm = 0,00098 |
| Friedman (5 plis) | Comparer 6 modèles appariés par pli | χ² = 23,2, p = 0,0003 ; rang moyen forêt 1,4, K-NN 2,0, SVM 2,6 |
| McNemar exact (2024) | Deux règles sur les mêmes observations | Différences significatives, sens variable selon le seuil de chaque modèle |

Corrections de Benjamini–Hochberg ou Holm par famille. Les cellules-jours voisines ne sont pas indépendantes : les tailles d’effet sont l’information principale.

![Courbes ROC et précision-rappel 2024 des six modèles optimisés](figures/optimisation/roc_pr_2024.png)

### Benchmark complémentaire XGBoost et AdaBoost

Deux familles de boosting complètent le comparatif, avec des pipelines hermétiques : un `ColumnTransformer` ajusté dans chaque pli chronologique apprend l'imputation médiane puis la standardisation des 24 mesures, sans jamais exposer 2024 au réglage. Quatre réglages par famille sont sélectionnés par F1 moyen sur les plis 2019–2023. Sur la validation 2024 au seuil 0,50 : **XGBoost** F1 0,122 · AP 0,108 · ROC-AUC 0,619 ; **AdaBoost** F1 0,128 · AP 0,101 · ROC-AUC 0,615. Le lot est publié dans [`results/boosting/`](results/boosting/benchmark/), affiché dans Model Arena (courbes ROC et précision-rappel, matrice de confusion normalisée) et expliqué par SHAP en stratégie permutation. Le test 2025 n'est pas ouvert.

### Interprétation du modèle gelé (validation 2024)

L’importance par permutation (baisse d’AP 2024, 5 répétitions) place pour le SVM la température moyenne en tête (0,024), devant le vent moyen, le DC, le VPD maximal et le jour de l’année (≈ 0,011–0,013). Un arbre de profondeur 3 donne des règles lisibles : la part de détections du train passe de 2,3 % (FWI ≤ 13,5 et VPD ≤ 1,3 kPa) à 46,8 % (FWI > 30,7, DC > 535, NDVI > 0,3) ; son AP 2024 (0,093) reste inférieure à celle du SVM (0,112). Détails : [`results/interpretation/`](results/interpretation/), `python -m src.interpretation --output …`.

![Importance par permutation, SVM et forêt optimisée](figures/optimisation/importance_permutation.png)

### Premier benchmark chronologique (conservé)

Le premier lot (`results/benchmark_final/`) utilisait cinq validations annuelles 2019–2023 apprenant sur les années antérieures et 2 à 6 réglages par modèle.

| Modèle obligatoire | F1 CV moyen | F1 2024 à 0,50 | ROC-AUC 2024 | AP 2024 |
|---|---:|---:|---:|---:|
| Zero-R | 0,000 | 0,000 | 0,500 | 0,076 |
| GaussianNB | 0,410 | 0,174 | 0,631 | 0,122 |
| Arbre | 0,425 | 0,160 | 0,608 | 0,100 |
| Random Forest | 0,430 | 0,167 | 0,615 | 0,104 |
| K-NN | 0,386 | 0,126 | 0,601 | 0,098 |
| SVM | 0,412 | 0,123 | 0,630 | 0,120 |

## Annexe : expériences complémentaires et historique

### Reproduction

Après activation du venv, depuis la racine, employer des dossiers de sortie neufs pour les expériences. Les commandes ci-dessous écrivent les calculs de développement sous `results/local_runs/` pour permettre la comparaison avec les tables publiées.

```bash
python -m src.audit_data --output results/local_runs/audit
python -m src.statistical_analysis --output results/local_runs/statistiques
python -m src.models --output results/local_runs/benchmark
python -m src.feature_comparison --output results/local_runs/benchmark/ablation_train.csv
python -m src.development_profiles --output results/local_runs/profils
```

Pour examiner le test final, lire le [résultat déjà publié](results/test_final/result.json). Les tests automatiques vérifient sa cohérence avec les prédictions archivées. Pour reconstruire le PDF dans une copie de travail, lancer `PANDOC_PDF_ENGINE=weasyprint python -m src.build_report` (page de garde, sommaire et chapitres numérotés), puis `python -m src.build_report --verify` pour comparer les 26 tableaux au PDF. Sans cette variable, Pandoc utilise XeLaTeX. Le gabarit Markdown accepte des tableaux injectés depuis les CSV et la figure ROC/PR est régénérée à partir des scores. Les versions du lot et les temps sont inclus dans le manifeste et les CSV. L’installation locale de l’app se limite aux dépendances Python.

### Expériences complémentaires et vérification

Après le gel, l’expérience de taille conserve les réglages du benchmark et mesure trois tirages par taille sur 2024. Le CSV comporte le F1 au seuil 0,50 et les temps de calcul. Le résultat de chaque tirage est accessible dans [le tableau complet](results/post_freeze/size_2024/learning_curves.csv).

```bash
python -m src.learning_curves --output results/local_runs/size_2024
```

Le PDF livré a été produit avec Pandoc et WeasyPrint. Pour contrôler le PDF existant, installer Poppler (commande `pdftotext`) et lancer `python -m src.build_report --verify` depuis la racine. Pour utiliser ce moteur, installer `weasyprint==70.0` avec ses dépendances système et définir la variable d’environnement `PANDOC_PDF_ENGINE` à `weasyprint` avant de lancer `python -m src.build_report`. Le moteur par défaut reste XeLaTeX.

Le brut unique est `data/raw/dataset.csv`. Le notebook 01 exécute le nettoyage et écrit les exports historiques. Pour l’exécuter sans écraser ses propres exports, utiliser un clone de travail. Le notebook 02 documente fuites, valeurs manquantes, extrêmes, normalisation, encodage et plis K-Fold. Le notebook 03_model_training_evaluation analyse le lot K-Fold, les erreurs et le test 2025. Le notebook 03_zeror_naive_bayes reproduit l’expérience historique distincte.

### Organisation des lots historiques

| Emplacement ou contribution | Contenu |
|---|---|
| src/preprocessing.py, src/models.py | Contrat commun, plis et recherches |
| src/app.py, src/ui/, src/eda_view.py | Sept espaces Streamlit et services |
| notebooks/, src/siad03_nb/, src/siad03_extensions/ | Lots de développement historiques et analyses complémentaires |
| results/benchmark_final/, results/test_final/ | Lots actifs des six modèles et décision gelée |
| results/boosting/ | Benchmark complémentaire XGBoost et AdaBoost (`ColumnTransformer`, validation 2024) |
| models/, results/protocole_propose.json | Pipelines et paramètres historiques conservés pour traçabilité |

Le plan de démarrage est conservé dans une version publique anonymisée. Les contributions se vérifient par commit. Les documents des premiers lots décrivent leur état à la date de rédaction. [Plan initial](docs/Plan_initial_equipe.pdf)

Les variantes complémentaires isolent certains effets du nombre de voisins, de la pondération, de la profondeur, de l’élagage, du nombre d’arbres ou du noyau. Elles utilisent les cinq plis du train et laissent le modèle publié inchangé. GaussianNB dispose déjà de 14 valeurs de lissage dans le benchmark. Reproduction dans un dossier neuf :

```bash
python -m src.parameter_sensitivity --output results/local_runs/parameters
```

![F1 de validation 2024 selon la taille d’apprentissage, trois tirages par modèle](results/post_freeze/size_2024/learning_curves.png)

À 6 000 puis 12 000 lignes, le F1 moyen de K-NN reste voisin de 0,128. Pour SVM, les trois moyennes se situent entre 0,119 et 0,123. Sur cette saison et au seuil de 0,50, augmenter la taille dans la plage étudiée ne garantit donc pas un gain.

Sur les cinq saisons internes, retirer la pondération des classes de la forêt fait passer son F1 moyen de 0,4305 à 0,3927. Passer de 32 à 48 arbres le porte à 0,4317. Ces comparaisons dépendent des autres réglages maintenus constants. [Scores par pli et paramètres modifiés](results/post_freeze/parameters)

### Réévaluation du 24 novembre

Le benchmark actif conserve ses 24 entrées, ses validations chronologiques et le SVM gelé. La réévaluation ajoute un diagnostic classique KFold à cinq plis sur 2012–2023. Les scores d’apprentissage et de validation complémentaires sont comparés aux mêmes hyperparamètres gelés. Reproduire le diagnostic dans un répertoire neuf :

```bash
python -m src.kfold_diagnostic --output results/local_runs/diagnostic_kfold
```

L’auteur du lot secondaire a ajouté les notebooks 04_knn et acp, le résumé K-NN et quatre objets sérialisés avec scikit-learn 1.9.0. Ces notebooks emploient 25 entrées dont ndvi_normal. Leur reproduction se fait dans un environnement distinct de celui de Wildfire Atlas (1.8.0). Avec 12 composantes et 2 001 voisins, leur Average Precision sur 2024 est 0,105225. Le registre de l’application continue de charger les pipelines du benchmark publié. [Audit des douze critères, vérifications et proposition au responsable](docs/AUDIT_REEVALUATION.md) · [Rapport collectif](docs/Rapport_MiniProject.pdf)

### Reproduire le diagnostic des alertes

Depuis la racine, la commande suivante lit les scores SVM de validation déjà publiés et écrit trois CSV dans un dossier neuf. Elle reproduit les effectifs aux trois seuils du protocole, les erreurs mensuelles au seuil gelé et la fiabilité par tranche de score.

```bash
python -m src.validation_alerts --output results/local_runs/alertes_2024
```

Dans **Model Arena → Alertes du SVM en 2024**, comparer les lignes 0,20 et 0,35. Les F1 sont proches, mais le seuil bas produit 2 216 fausses alertes supplémentaires pour 216 détections supplémentaires retrouvées. Dans **Prediction Studio → Fichier CSV**, télécharger l’exemple, saisir jusqu’à 1 000 cellules-jours puis exporter les classes et scores. [Mode d’emploi et unités](docs/INTERFACE.md)

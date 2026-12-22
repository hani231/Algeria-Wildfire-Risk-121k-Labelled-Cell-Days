# Wildfire Atlas — classification des détections d’incendie en Algérie

**Application en ligne : [wildfire-atlas-algerie.streamlit.app](https://wildfire-atlas-algerie.streamlit.app)** (Streamlit Community Cloud, Python 3.12).

Mini-projet de fouille de données (parcours A : classification supervisée). Six classifieurs du cours sont comparés pour distinguer les cellules-jours avec et sans détection satellitaire d’incendie, puis exposés dans une application Streamlit.

[Rapport PDF (33 pages)](docs/Rapport_MiniProject.pdf) · [Source éditable](docs/Rapport_MiniProject.md) · [Guide de l’interface](docs/INTERFACE.md) · [Conformité au cahier des charges](docs/MATRICE_CONFORMITE.csv) · [Notebooks](notebooks/README.md) · [Historique](docs/HISTORIQUE.md)

**Sommaire.** [1. Présentation, objectifs et données](#1-présentation-objectifs-et-données) · [2. Installation et exécution](#2-installation-exécution-locale-et-accès-aux-données) · [3. Rôles et contributions](#3-rôles-des-membres-et-matrice-des-contributions) · [4. Résultats clés](#4-résultats-clés-et-synthèse)

## 1. Présentation, objectifs et données

**Contexte.** Les feux de forêt de l’été algérien menacent forêts, cultures et habitations. On cherche à savoir dans quelle mesure la météo du jour, son historique récent, les indices du système canadien FWI et la végétation (NDVI) distinguent une cellule de 0,1° où un feu a été détecté d’une cellule-jour sans détection.

**Objectifs scientifiques.** (1) Nettoyer et explorer un jeu de données réel sans fuite d’information ; (2) tester statistiquement les associations entre variables et détections ; (3) implémenter, optimiser par validation croisée K-Fold (K = 5) et comparer Zero-R, K-NN, arbre de décision, Random Forest, Naïve Bayes et SVM ; (4) mesurer la règle retenue sur une saison tenue à l’écart, après l’avoir gelée dans Git. **Objectif applicatif.** Une application qui explore les données, compare les modèles et classe une cellule-jour saisie à la main ou par fichier CSV, avec une probabilité.

**Données.** [Algeria Wildfire Risk – 121k labelled cell-days](https://www.kaggle.com/datasets/abdelmaleknedjar/algeria-wildfire-risk-121k-labelled-cell-days) (CC BY 4.0 ; météo Open-Meteo/ERA5-Land, détections NASA FIRMS VIIRS, NDVI MODIS). Le brut versionné `data/raw/dataset.csv` (45,5 Mo) compte **121 869 lignes, 37 attributs et 1 423 cellules**, de juin à octobre 2012–2025 ; il dépasse donc les minimums de 10 000 lignes et 10 attributs. La cible `label` vaut 1 si une détection répond aux critères du producteur ; les négatifs sont échantillonnés par le producteur, ce qui limite l’interprétation à une classification rétrospective. [Dictionnaire](docs/dictionnaire_colonnes.md) · [Sources et attributions](docs/SOURCES.md)

**Protocole (non négociable).**

| Partition | Années | Lignes | Positifs | Usage |
|---|---|---:|---:|---|
| Entraînement | 2012–2023 | 104 979 | 27,2 % | Recherche d’hyperparamètres par K-Fold (K = 5) |
| Validation | 2024 | 8 423 | 7,6 % | Comparaison des modèles et choix du seuil |
| Test | 2025 | 8 467 | 13,3 % | Mesure de deux décisions successives, chacune gelée dans Git avant lecture |

- `split`, `sample_kind`, `n_detections` et `max_frp` ne sont jamais des prédicteurs (les trois derniers reproduisent la cible à 100 %) ; dates, coordonnées, identifiants, `days_since_last_fire`, `ndvi_normal` et `ndvi_anomaly` sont aussi exclus. 24 prédicteurs numériques restent (`config/protocole.json`).
- Imputation, mise à l’échelle et discrétisation sont des étapes de `Pipeline` scikit-learn, réapprises dans chaque pli : aucune statistique de 2024 ou 2025 n’influence l’apprentissage.

## 2. Installation, exécution locale et accès aux données

Prérequis : Python 3.12 et Git. Toutes les données nécessaires sont dans le dépôt (aucun téléchargement externe).

```bash
git clone https://github.com/hani231/Algeria-Wildfire-Risk-121k-Labelled-Cell-Days.git
cd Algeria-Wildfire-Risk-121k-Labelled-Cell-Days
python3.12 -m venv .venv           # Windows : py -3.12 -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q                # 361 tests, environ 2 minutes
python -m streamlit run src/app.py # ouvrir l’adresse locale affichée
```

Sous Windows, définir `$env:PYTHONUTF8 = "1"` avant les commandes. Versions testées : scikit-learn 1.8.0, Streamlit 1.51.0, SHAP 0.54.1 (`requirements.txt`). Application déployée sur Streamlit Community Cloud : [wildfire-atlas-algerie.streamlit.app](https://wildfire-atlas-algerie.streamlit.app) (point d’entrée `src/app.py`, Python 3.12). Après une période sans visite, elle se met en veille : cliquer sur « Yes, get this app back up! » et attendre environ une minute.

**Parcours conseillé dans l’application** (neuf espaces). *Data Explorer* (statistiques descriptives, valeurs manquantes, histogrammes/KDE, fréquences et part de détections par modalité, corrélations, filtres) → *Scientific Insights* (protocole, tests statistiques) → *Model Arena* (optimisation K-Fold avant/après, ROC, précision-rappel, matrice de confusion à seuil réglable, interprétation ; test final 2025 de la décision gelée ; alertes 2024) → *Prediction Studio* (prédiction **instantanée** : scénarios tirés du train, curseurs sur les huit variables les plus influentes, comparaison des six modèles, courbe de sensibilité ; ou fichier CSV) → *Explainability* (SHAP) → *Key Findings* (cinq constats chiffrés) → *Team* (rôles et contributions).

| Prediction Studio | Model Arena · Test final 2025 |
|---|---|
| ![Prediction Studio](docs/captures/prediction-studio.png) | ![Model Arena, vue Test final 2025](docs/captures/model-arena-test-2025.png) |
| **Key Findings** | **Data Explorer** |
| ![Key Findings](docs/captures/key-findings.png) | ![Data Explorer, statistiques descriptives](docs/captures/data-explorer.png) |

Captures 1440 × 900 de l’application (décembre 2026), dans [docs/captures/](docs/captures/).

**Reproduire les résultats** (dossiers de sortie neufs, la commande refuse d’écraser) :

```bash
python -m src.statistical_tests data   --output results/local_runs/stats_data
python -m src.optimisation             --output results/local_runs/kfold   # ≈ 1 h 30 sur 4 cœurs
python -m src.boosting_benchmark        --output results/local_runs/boosting  # XGBoost et AdaBoost, ≈ 4 min
python -m src.statistical_tests models --output results/local_runs/stats_models --lot results/local_runs/kfold
python -m src.optimisation_figures                                          # figures/optimisation/
python -m src.analyse_2024_kfold       --output results/local_runs/analyse_2024  # erreurs et intervalles 2024, ≈ 1 min
python -m src.qualite_variables        --output results/local_runs/qualite       # valeurs manquantes et extrêmes
PANDOC_PDF_ENGINE=weasyprint python -m src.build_report                     # rapport (Pandoc + weasyprint==70.0)
python -m src.build_report --verify                                         # contrôle des tableaux du PDF
```

`src/final_evaluation_kfold.py` n’ouvre 2025 que si `results/optimisation_kfold/decision.json` est identique à sa version commitée et si les empreintes du modèle, du protocole et du brut sont inchangées ; son résultat est déjà publié dans `results/test_final_kfold/`.

| Dossier | Contenu |
|---|---|
| `data/` | Brut unique `data/raw/dataset.csv` et exports nettoyés (`data/processed/`) |
| `notebooks/` | 01 EDA et nettoyage · 02 prétraitement, fuites, normalisation, encodage · 03 entraînement, optimisation et évaluation · lots complémentaires |
| `src/` | `app.py` (entrée Streamlit), `preprocessing.py`, `models.py`, `optimisation.py`, `statistical_tests.py`, `final_evaluation_kfold.py`, `ui/` |
| `results/` | `optimisation_kfold/` (lot K-Fold), `statistical_tests/`, `test_final_kfold/`, `analyse_2024_kfold/` (erreurs et incertitude), `qualite_variables/`, `benchmark_final/` et `test_final/` (premier benchmark chronologique) |
| `docs/` | Rapport PDF et source Markdown, guides, audits |
| `tests/` | Tests pytest exécutés par GitHub Actions sous Ubuntu et Windows |

## 3. Rôles des membres et matrice des contributions

Conformément à la règle d’anonymat, seuls les codes étudiants figurent ici. Les contributions se vérifient dans l’historique Git et les Pull Requests.

**Transparence sur l’usage de l’IA.** L’équipe a utilisé l’assistant Claude Code. Au tag `v1.2-rendu`, 48 commits sur 199 (hors fusions) le mentionnent : 15 du 1er décembre 2026, 14 du 7, 14 du 19 et 5 du 22, tous réalisés par SIAD03. L’assistant n’a pas servi seulement à la rédaction, à la documentation et au débogage : il a aussi écrit du code et lancé des expériences, notamment les tests statistiques, l’optimisation K-Fold, la comparaison des modèles, des pages de l’application, des tests automatiques et le rapport. Les commits concernés se retrouvent avec `git log --no-merges -i --grep=claude v1.2-rendu`. Neuf d’entre eux (`0cffb3b` à `d9c9568`, 7 décembre) sont signés « Claude », car l’identité Git n’avait pas pu être définie dans l’environnement distant ; ils ne sont pas réécrits. Aucun modèle de langage ne sert de modèle de prédiction, et l’équipe reste responsable de l’exactitude du code et des résultats.

| Membre | Responsabilités |
|---|---|
| SIAD03 | Audit et nettoyage, EDA, tests statistiques, Zero-R et Naïve Bayes, application Streamlit, intégration du benchmark ; optimisation K-Fold des six modèles, notebooks 02–03, rapport et README (branche `feature/major-project-improvements`, avec assistance de développement). |
| IASD17 | Arbre de décision historique (d8d06a9) ; tranches de score, studio par lot et page SHAP globale et individuelle (4bea315 à 56c9285) ; benchmark complémentaire XGBoost/AdaBoost avec `ColumnTransformer` (branche `feature/iasd17-boosting`, décembre 2026). [Contribution](docs/CONTRIBUTION_IASD17.md) |
| IASD12 | Dépôt, cadrage initial et lot K-NN/ACP (39531eb : deux notebooks, résumé et quatre modèles sauvegardés, ces derniers conservés dans l’historique à ce commit) ; lot ensuite corrigé par SIAD03 d’après le travail d’IASD12. |

**Matrice des contributions** (● responsable principal, ○ contribution ; établie à partir des fichiers modifiés dans l’historique Git).

| Tâche | SIAD03 | IASD17 | IASD12 |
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

| Modèle | Réglage retenu | AP CV défaut → optimisé (± écart type) | ROC-AUC CV | AP 2024 | F1 2024 (seuil) | AP 2025 | F1 2025 |
|---|---|---:|---:|---:|---:|---:|---:|
| Zero-R | classe majoritaire | 0,270 → 0,270 ± 0,024 | 0,500 | 0,076 | 0,142 (0,25) | 0,133 | 0,234 |
| Naïve Bayes | CategoricalNB, 20 quantiles, α = 0,1 | 0,404 → 0,436 ± 0,098 | 0,703 | 0,107 | 0,176 (0,75) | 0,174 | 0,256 |
| Arbre | Gini, profondeur 16, ≥ 200/feuille, ccp_alpha 10⁻⁴ | 0,314 → 0,496 ± 0,075 | 0,734 | 0,103 | 0,177 (0,40) | 0,169 | 0,278 |
| Random Forest | 200 arbres, entropie, profondeur 16 | 0,516 → 0,540 ± 0,076 | 0,758 | 0,105 | 0,182 (0,40) | 0,179 | 0,276 |
| K-NN | K = 201, euclidienne, pondéré, Min-Max | 0,401 → 0,527 ± 0,078 | 0,752 | 0,103 | 0,179 (0,20) | 0,172 | 0,279 |
| **SVM** | **polynomial degré 2, C = 1, Yeo-Johnson** | 0,500 → 0,520 ± 0,078 | 0,749 | **0,112** | 0,178 (0,20) | **0,187** | 0,277 |
| XGBoost (complément) | taux 0,05, profondeur 3, 400 arbres | 0,544 ± 0,089 | 0,760 | 0,107 | 0,178 (0,20) | non mesuré | non mesuré |
| AdaBoost (complément) | taux 1,0, 60 arbres | 0,489 ± 0,093 | 0,733 | 0,101 | 0,178 (0,40) | non mesuré | non mesuré |

XGBoost et AdaBoost (lot d’IASD17) sont optimisés sur les mêmes cinq plis, mais ne participent pas à la décision. Toutes les métriques (accuracy, précision, rappel, F1, F1 macro et pondéré, ROC-AUC, PR-AUC, MCC, Brier) et les matrices de confusion sont dans [`results/optimisation_kfold/validation_2024.csv`](results/optimisation_kfold/validation_2024.csv) et [`results/test_final_kfold/all_models.csv`](results/test_final_kfold/all_models.csv) ; les courbes dans [`figures/optimisation/`](figures/optimisation/).

**Décision.** Règle fixée avant lecture de 2025 : AP 2024 maximale, puis seuil de F1 2024 maximal. Le SVM polynomial au seuil 0,20 a été gelé au commit `cf9d095`, puis mesuré : **sur 2025, précision 0,173, rappel 0,692, F1 0,277, ROC-AUC 0,632, AP 0,187** ; 776 des 1 122 détections retrouvées, 3 708 fausses alertes. La discrimination reste faible (ROC-AUC ≈ 0,63), sans doute parce que l’allumage dépend aussi de l’activité humaine, absente des données.

**Deux décisions, deux ouvertures de 2025.** Une première étude, plus réduite, avait déjà gelé un SVM linéaire (commit `ece0598`) puis l’avait mesuré sur 2025 : 0,158 / 0,802 / 0,263 / 0,610 / 0,178, avec 4 814 fausses alertes. La seconde la remplace parce que le cahier des charges demande une recherche K-Fold par modèle, et non parce qu’elle serait meilleure sur 2024 : l’AP 2024 de la première était plus élevée (0,120 contre 0,112), un écart qui reste dans l’incertitude d’une saison. La seconde étude a été conçue après la publication du premier résultat ; la comparaison des deux est donc descriptive.

**Incertitude.** Sur 2 000 tirages de journées entières de 2024, l’intervalle à 95 % de l’avance d’AP du SVM contient zéro face à la forêt, à K-NN et à Naïve Bayes ([`results/analyse_2024_kfold/`](results/analyse_2024_kfold/)). La règle désigne le SVM ; elle ne prouve pas qu’il est le meilleur.

**Pourquoi ces choix d’optimisation.** Les espaces suivent les notions du cours : K, distance et normalisation pour K-NN ; Gini/entropie, profondeur et élagage (pré- et coût-complexité) pour l’arbre ; nombre d’arbres et de variables par nœud pour la forêt ; variante gaussienne (± Yeo-Johnson, justifiée par Shapiro–Wilk) ou catégorielle avec lissage de Laplace pour Naïve Bayes ; noyaux linéaire/RBF/polynomial, C et γ pour le SVM. Le gain est fort là où le défaut surapprend (arbre : AP apprentissage 1,00 contre 0,31 en contrôle) ou sous-lisse (K-NN, K = 5). Limites : K = 201 était en bord de grille ; la recherche étendue à K = 301 et 401 (mêmes plis) montre un plateau (AP 0,5273 → 0,5279 → 0,5278, écart très inférieur à l’écart type de 0,08), donc le pipeline publié est conservé ([`results/knn_grille_etendue/`](results/knn_grille_etendue/)) ; l’AP 2024 de Naïve Bayes recule après réglage (0,120 → 0,107), non corrigé pour ne pas sélectionner sur 2024. Le SVM est recherché sur 10 000 lignes par pli : sur tout le train, son AP K-Fold passe de 0,520 à 0,536 pour un ajustement 70 fois plus long ([`results/svm_taille_apprentissage/`](results/svm_taille_apprentissage/)).

### Encodage explicite des variables qualitatives (ablation K-Fold)

Les 24 prédicteurs sont numériques ; deux variables qualitatives en sont dérivées sans information nouvelle : le **mois** (depuis `doy`, encodé en One-Hot, 12 colonnes) et la **classe de danger FWI** (bornes EFFIS 5,2 / 11,2 / 21,3 / 38 / 50, encodée en ordinal de « Très faible » à « Extrême »). Le One-Hot convient au mois, nominal (aucun ordre ni distance artificielle entre juin et octobre pour K-NN et le SVM) ; l’ordinal convient à la classe FWI, dont l’ordre « Faible < Élevé < Extrême » a un sens. Un `ColumnTransformer` les ajoute au prétraitement de chaque modèle optimisé, appris dans chaque pli ([`src/encodage.py`](src/encodage.py)). Sur les **mêmes cinq plis** puis sur 2024 :

| Modèle | AP CV 24 entrées | AP CV 37 entrées | Plis améliorés | AP 2024 24 → 37 |
|---|---:|---:|:---:|---:|
| Naïve Bayes | 0,436 ± 0,098 | 0,446 ± 0,101 | 5/5 | 0,107 → 0,108 |
| Arbre | 0,496 ± 0,075 | 0,497 ± 0,075 | 3/5 | 0,103 → 0,100 |
| Random Forest | 0,540 ± 0,076 | 0,537 ± 0,073 | 2/5 | 0,105 → 0,106 |
| K-NN | 0,527 ± 0,078 | 0,524 ± 0,075 | 2/5 | 0,103 → 0,106 |
| SVM | 0,520 ± 0,078 | 0,525 ± 0,072 | 2/5 | 0,112 → 0,109 |

Les écarts (≤ 0,01) restent très inférieurs à la dispersion entre plis : `doy` et `fwi` portent déjà cette information. Seul Naïve Bayes gagne de façon régulière, probablement parce que le mois lui fournit une catégorie saisonnière que la discrétisation de `doy` en quantiles ne reproduit pas. La décision gelée n’est donc pas modifiée et 2025 n’est pas lu. Les lignes de référence reproduisent exactement les AP CV publiées, ce que vérifie `tests/test_encodage.py`. [Résultats](results/encodage_kfold/) · `python -m src.encodage --output results/local_runs/encodage` (≈ 8 min).

### Tests statistiques (train 2012–2023)

| Test | Pourquoi ce test | Résultat principal |
|---|---|---|
| Shapiro–Wilk | Vérifier la normalité avant un test t/ANOVA | 40/48 combinaisons non normales → tests de rang |
| Mann–Whitney U + r bisérial | 2 groupes indépendants, distributions non normales | Effets moyens : VPD (0,36), FFMC, FWI, humidité (−0,34), température (0,34) ; vent négligeable |
| Kruskal–Wallis + ε² | Plus de 2 groupes indépendants (cinq mois), distributions non normales | Écarts forts entre mois : DC (0,52), variation du NDVI sur 32 jours (0,50), température sur 7 jours (0,46) |
| Khi-deux + V de Cramér | Indépendance de deux variables qualitatives | Mois × label V = 0,27 ; quartile FWI × label V = 0,27 (9,5 % → 40,9 % de détections) |
| Spearman | Relations monotones, robustes aux extrêmes | 10 paires avec ρ ≥ 0,9 en valeur absolue (DMC/BUI, ISI/FWI) : redondance contraire à l’hypothèse de Naïve Bayes |
| Test des signes apparié (cellule × année) | Réduire la pseudo-réplication | 12/12 années : +3,1 °C et −10,1 points d’humidité les jours positifs, p Holm = 0,00098 |
| Friedman (5 plis) | Comparer 6 modèles appariés par pli | χ² = 23,2, p = 0,0003 ; rang moyen forêt 1,4, K-NN 2,0, SVM 2,6 |
| McNemar exact (2024) | Deux règles sur les mêmes observations | Différences significatives, sens variable selon le seuil de chaque modèle |

Corrections de Benjamini–Hochberg ou Holm par famille. Les cellules-jours voisines ne sont pas indépendantes : les tailles d’effet sont l’information principale.

![Courbes ROC et précision-rappel 2024 des six modèles optimisés](figures/optimisation/roc_pr_2024.png)

### Benchmark complémentaire XGBoost et AdaBoost

Deux familles de boosting complètent le comparatif, avec des pipelines hermétiques : un `ColumnTransformer` ajusté dans chaque pli chronologique apprend l'imputation médiane puis la standardisation des 24 mesures, sans jamais exposer 2024 au réglage. Quatre réglages par famille sont sélectionnés par F1 moyen sur les plis 2019–2023. Sur la validation 2024 au seuil 0,50 : **XGBoost** F1 0,122 · AP 0,108 · ROC-AUC 0,619 ; **AdaBoost** F1 0,128 · AP 0,101 · ROC-AUC 0,615. Le lot est publié dans [`results/boosting/`](results/boosting/benchmark/), affiché dans Model Arena (courbes ROC et précision-rappel, matrice de confusion normalisée) et expliqué par SHAP en stratégie permutation. 2025 n’est pas ouvert pour ces deux modèles.

### Interprétation du modèle gelé (validation 2024)

L’importance par permutation (baisse d’AP 2024, 5 répétitions) place pour le SVM la température moyenne en tête (0,024), devant le vent moyen, le DC, le VPD maximal et le jour de l’année (≈ 0,011–0,013). Un arbre de profondeur 3 donne des règles lisibles : la part de détections du train passe de 2,3 % (FWI ≤ 13,5 et VPD ≤ 1,3 kPa) à 46,8 % (FWI > 30,7, DC > 535, NDVI > 0,3) ; son AP 2024 (0,093) reste inférieure à celle du SVM (0,112). Détails : [`results/interpretation/`](results/interpretation/), `python -m src.interpretation --output …`.

![Importance par permutation, SVM et forêt optimisée](figures/optimisation/importance_permutation.png)

### Limites

Une détection satellitaire n’est pas un incendie confirmé ; les négatifs sont échantillonnés par le producteur, donc la probabilité affichée n’est pas un risque absolu ; les cellules voisines d’un même jour ne sont pas indépendantes ; la saison 2025 a mesuré deux décisions successives, toutes deux publiées, et la seconde étude a été conçue après le premier résultat. L’outil sert l’analyse rétrospective et ne remplace pas un système d’alerte officiel.

**Lots d’IASD12 et d’IASD17 mis au protocole commun (v1.1).** Le K-NN/ACP d’IASD12 est rejoué avec les 24 variables (sans `ndvi_normal`), un `Pipeline` par pli et un choix par K-Fold, sans charger 2025 : meilleur réglage K-NN sans ACP, k = 401, AP CV 0,509, AP 2024 0,103 ([`results/knn_acp_kfold/`](results/knn_acp_kfold/)). XGBoost et AdaBoost d’IASD17 sont réévalués sur les mêmes plis K-Fold : AP CV 0,544 et 0,489, AP 2024 0,107 et 0,101 ([`results/boosting_kfold/`](results/boosting_kfold/)). La décision gelée ne change pas ; `tests/test_protocole_sources.py` refuse toute variable interdite ou sélection de 2025 dans ces sources.

Le premier benchmark chronologique, les expériences complémentaires et leur reproduction sont décrits dans [docs/HISTORIQUE.md](docs/HISTORIQUE.md).

### Licence

Le code est distribué sous licence [MIT](LICENSE) (Équipe PROJ-IASD12 · IASD17 · SIAD03). Les données restent sous licence CC BY 4.0 de leur producteur ; attributions dans [docs/SOURCES.md](docs/SOURCES.md).

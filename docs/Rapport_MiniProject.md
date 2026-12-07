---
title: "Wildfire Atlas"
subtitle: "Classification rétrospective des détections en Algérie et dans les cellules voisines"
author: "Équipe PROJ-IASD12 · IASD17 · SIAD03"
date: "Mini-projet de fouille de données · 7 décembre 2026"
geometry: "a4paper,margin=21mm"
fontsize: 11pt
colorlinks: true
lang: fr
toc-title: "Table des matières"
---

> **Version du 7 décembre 2026.** Plan réorganisé selon le pipeline (première étude en annexe), questions de recherche explicites, ablation de l’encodage explicite (mois One-Hot, classe de danger FWI ordinale), application alignée sur la décision K-Fold avec prédiction instantanée, limites et considérations éthiques. Ce rapport répond aussi au retour pédagogique du 23 novembre 2026. Il est déposé sous le nom demandé `docs/Rapport_MiniProject.pdf`, intègre le benchmark XGBoost/AdaBoost avec `ColumnTransformer`, la matrice de confusion normalisée et la courbe précision-rappel, et ajoute le test de Kruskal–Wallis.

# Introduction

## Résumé et question de recherche

Peut-on distinguer les cellules-jours avec détection satellitaire à partir de la météo, de la végétation et de la saison ? La cible vaut 1 lorsqu’une détection répond aux critères du producteur. Les négatifs sont échantillonnés. La proportion de jours positifs dans le tableau dépend de ce plan de collecte.

Notre comparaison porte sur six familles de classifieurs. Une première étude a utilisé cinq plis chronologiques et des grilles réduites ; sa règle gelée retrouve 900 des 1 122 détections de 2025 avec 4 814 faux positifs. Une seconde étude, qui forme le corps de ce rapport (la première est reportée en annexe), optimise systématiquement les six modèles par GridSearchCV ou RandomizedSearchCV avec K-Fold à cinq plis (1 860 ajustements), les compare avant et après réglage, puis gèle sur 2024 un SVM polynomial au seuil 0,20. Ouvert une seule fois après ce gel, le test 2025 donne une précision de 17,3 %, un rappel de 69,2 %, un F1 de 0,277, une ROC-AUC de 0,632 et une Average Precision de 0,187, avec 3 708 faux positifs. Le gain sur la première règle est réel mais modeste. Cinq familles de tests statistiques (Shapiro–Wilk, Mann–Whitney, khi-deux, Kruskal–Wallis, Spearman) et deux comparaisons de modèles (Friedman, McNemar) complètent l’analyse. Un benchmark complémentaire évalue XGBoost et AdaBoost dans des pipelines hermétiques à `ColumnTransformer`, avec matrice de confusion normalisée et courbe précision-rappel ; il ne modifie pas la décision gelée. La météo de la journée limite l’usage prospectif.

## Plan du rapport

Le rapport suit le pipeline de fouille de données. Le chapitre 2 décrit les données, leur nettoyage et les tests statistiques réalisés sur le train 2012–2023. Le chapitre 3 rappelle la théorie des six classifieurs, du boosting et des métriques. Le chapitre 4 présente le prétraitement et l’encodage, l’optimisation systématique par K-Fold (K = 5) et l’évaluation multicritère sur 2024. Le chapitre 5 rapporte le test unique sur 2025 après le gel de la décision. Le chapitre 6 présente le benchmark complémentaire XGBoost et AdaBoost, le chapitre 7 interprète les modèles, le chapitre 8 décrit l’application et les contributions, et le chapitre 9 répond aux questions de recherche, discute les limites et conclut. L’annexe conserve la première étude par validation chronologique, dont la décision a été remplacée.

**Questions de recherche.**

- **Q1.** Quelles variables météorologiques, d’indices FWI et de végétation diffèrent significativement entre cellules-jours avec et sans détection ?
- **Q2.** Quel gain l’optimisation des hyperparamètres par K-Fold apporte-t-elle à chacun des six classifieurs, et ces différences sont-elles significatives ?
- **Q3.** Quelle performance la règle choisie sur 2024 atteint-elle sur la saison 2025, jamais utilisée pour un choix ?
- **Q4.** Quelles variables portent les décisions du modèle retenu, et ces explications sont-elles cohérentes avec la physique du feu ?

**Réponse au retour du 23 novembre 2026.** Les recommandations sont traitées aux endroits suivants : pipeline hermétique et `ColumnTransformer` (chapitres 3, 4 et 6) ; XGBoost/AdaBoost, matrice de confusion normalisée et courbe précision-rappel (chapitre 6) ; quatre volets analytiques de l’interface (chapitre 8) ; test de Kruskal–Wallis (section « Tests statistiques complémentaires », chapitre 2) ; rapport PDF de 15 à 30 pages déposé dans `docs/Rapport_MiniProject.pdf` (ce document).

**Règles du protocole.** La cible est `label`. Les années 2012–2023 servent à l’apprentissage, 2024 à la sélection et 2025 au test final. Les colonnes `split`, `sample_kind`, `n_detections` et `max_frp` décrivent la détection elle-même et sont exclues des prédicteurs. Tout prétraitement est appris dans les plis d’apprentissage, et aucun choix ne s’appuie sur 2025.

\newpage

# Données, exploration et tests statistiques

## Données et unités

Le fichier compte 121 869 lignes, 37 colonnes et 1 423 cellules de 0,1°. Il couvre juin à octobre de 2012 à 2025. Le rectangle d’étude inclut des cellules marocaines, tunisiennes et espagnoles. Nous conservons la population d’origine. Le producteur assemble détections VIIRS, météo ERA5-Land via Open-Meteo et indices MODIS/Terra MOD13Q1 v061.

| Famille | Mesures et unités |
|---|---|
| Météo du jour | Température min./moy./max. (°C), humidité min./moy. (%), vent moyen/max. (km/h), pluie (mm), déficit de pression de vapeur (kPa). |
| Historique météo | Pluie sur 7/30 jours (mm), jours depuis une pluie de 1 mm, moyennes sur 7 jours de température et d’humidité. |
| Indices de feu | FFMC, DMC, DC, ISI, BUI, FWI. Les agrégats journaliers et la réinitialisation annuelle limitent l’interprétation des seuils usuels. |
| Végétation et saison | NDVI, variation sur environ 32 jours, âge du composite (jours), jour dans l’année. |

Le dictionnaire complet et les conditions de licence figurent dans *docs/dictionnaire_colonnes.md* et *docs/SOURCES.md*.


## Nettoyage et exploration

L’audit vérifie les dates, la clé cellule/jour, les bornes physiques et les doublons. Aucun doublon exact ni violation des contrôles physiques répertoriés dans le fichier audité. Les trois variables *sample_kind*, *n_detections* et *max_frp* dérivent de la sélection ou de la cible. Elles sont retirées avant modélisation. La cible, la partition, les coordonnées, l’identifiant et l’année restent hors de la matrice explicative.

Le code source du producteur impose un délai pour l’historique des feux, un composite NDVI déjà clos et une normale 2000–2011. Les dates de construction et les événements FIRMS complets sont absents du CSV. La comparaison vérifiée sur 3 348 lignes communes à l’échantillon public soutient l’identification de la version, mais une reconstruction du combustible à partir du seul train laisse 7 481 écarts sur 98 822 antécédents visibles. Nous conservons l’exclusion de *days_since_last_fire*, *ndvi_normal* et *ndvi_anomaly*.

![Effectifs et part observée par année d’entraînement. Les variations concernent les cellules-jours échantillonnées.](results/siad03_extensions/exploration/annual.png){width=82%}

Le train contient 28 586 positifs sur 104 979 lignes (27,2 %). En 2024 il y en a 643 sur 8 423 (7,6 %). Un modèle trouvant bien la classe dominante peut donc manquer la totalité des détections. L’application permet de contrôler les valeurs manquantes, les distributions, les fréquences et les corrélations après chaque filtre. Les 24 entrées du modèle sont déjà numériques. Aucun encodage de catégories n’est nécessaire. Une KDE représente la distribution d’une mesure de l’échantillon.


## Associations de température et d’humidité

Pour chacune des deux variables, on compare les moyennes des classes dans chaque couple cellule/année où les deux classes existent. On calcule ensuite les écarts moyens annuels. Cette agrégation réduit la pseudo-réplication des cellules-jours. Le test binomial exact des signes porte sur les années aux écarts non nuls. Chaque année contribue un signe, quel que soit son nombre de cellules. Sous H0, un écart positif a une probabilité de 0,5 parmi les années sans égalité. H1 est bilatérale. Le choix du test évite une hypothèse de normalité sur douze amplitudes annuelles.

{{APPARIEMENTS}}

Dans les deux analyses, les douze années vont dans le sens d’une température plus élevée et d’une humidité plus basse les jours positifs. Pour chaque variable, p brute = 0,00048828. Holm corrige les deux tests de chaque famille, avec p ajustée = 0,00097656. La sensibilité mensuelle réduit l’amplitude des différences. Elle réutilise les mêmes observations. L’indépendance des saisons demeure incertaine et les associations ne permettent aucune conclusion causale.

![Écarts annuels entre les jours avec et sans détection, après appariement par cellule et année. Source : entraînement 2012–2023.](figures/ecarts_annuels.png){width=74%}


## Distributions et corrélations sur le train

![Distribution des variables observées selon la classe sur le train. La superposition des distributions limite la séparation par une mesure isolée.](figures/distributions_train.png){width=84%}

![Corrélations entre variables numériques du train. Des mesures météo liées peuvent transmettre une information similaire au modèle.](figures/correlations_train.png){width=68%}


## Tests statistiques complémentaires

Ces tests portent uniquement sur le train 2012–2023 (*src/statistical_tests.py*, résultats dans *results/statistical_tests/data/*). Le seuil est α = 0,05 et les familles de tests sont corrigées par Benjamini–Hochberg. Avec plus de 100 000 lignes, presque tout écart devient « significatif » : la taille d’effet est la grandeur interprétée.

**Normalité (Shapiro–Wilk).** Un test t ou une ANOVA supposent des distributions normales dans chaque groupe. Sur des échantillons de 500 observations par classe, 40 des 48 combinaisons variable × classe rejettent la normalité après correction ; pluie, DMC, ISI et BUI sont très asymétriques. Ce résultat justifie des tests de rang et, pour Naïve Bayes gaussien, la transformation de Yeo-Johnson testée dans la recherche d’hyperparamètres.

**Mann–Whitney U.** Pour chaque prédicteur, on compare deux groupes indépendants (cellules-jours avec et sans détection) sans hypothèse de normalité. H0 : une observation tirée de chaque groupe a autant de chances d’être la plus grande. La corrélation bisériale de rang r = 2U/(n₁n₀) − 1 mesure l’effet (|r| < 0,11 négligeable, < 0,28 faible, < 0,43 moyen).

{{MANN_WHITNEY}}

Les effets les plus nets concernent le déficit de pression de vapeur, FFMC, FWI, l’humidité et la température (|r| ≈ 0,32 à 0,36) ; le vent et le NDVI ont des effets négligeables malgré des p-values minuscules. Ces résultats rejoignent l’analyse appariée par cellule et année.

**Khi-deux d’indépendance.** Le mois et le quartile de FWI sont qualitatifs ; on teste leur indépendance avec la classe. Tous les effectifs attendus dépassent 5 (condition d’application). Le V de Cramér mesure l’intensité.

{{KHI2}}

La part de détections passe de 11,5 % en juin à 46,0 % en août, et de 9,5 % dans le premier quartile de FWI à 40,9 % dans le dernier. Ces taux décrivent l’échantillon apparié du producteur, pas un risque absolu.

**Kruskal–Wallis sur les mois.** Le test de Kruskal–Wallis généralise Mann–Whitney à k > 2 groupes indépendants. Nous comparons la distribution de chaque prédicteur entre les cinq mois de la saison (juin à octobre). H0 : les distributions sont identiques dans les cinq mois. La statistique H suit approximativement un khi-deux à k − 1 degrés de liberté ; la taille d’effet ε² = H/(n − 1) est interprétée avec les repères 0,01 (négligeable), 0,06 (faible), 0,14 (moyen) et au-delà (fort). Les p-values sont corrigées par Benjamini–Hochberg sur les 24 variables. Le jour de l’année, mécaniquement lié au mois, est le plus fort (ε² = 0,959) et n’est pas interprété.

{{KRUSKAL}}

Les écarts mensuels sont forts pour DC (ε² = 0,520), la variation du NDVI sur 32 jours (0,498), la température maximale sur 7 jours (0,458), DMC (0,443) et la température moyenne (0,433) ; le vent moyen (non affiché) reste négligeable (0,008). Cette hétérogénéité saisonnière justifie de valider sur une année entière plutôt que sur des lignes mélangées.

**Corrélations de Spearman.** La corrélation de rang capte les relations monotones non linéaires et résiste aux extrêmes. Dix paires dépassent |ρ| = 0,9 :

{{SPEARMAN}}

Cette redondance (DMC/BUI, ISI/FWI, températures entre elles) contredit l’indépendance conditionnelle de Naïve Bayes et explique en partie sa calibration médiocre. Elle n’empêche pas les arbres ni le SVM d’exploiter les variables.

**Limite commune.** Des cellules voisines observées le même jour partagent la même météo : les observations ne sont pas indépendantes et les p-values sont optimistes. L’analyse appariée précédente, qui agrège par année, répond en partie à cette limite.


\newpage

# Fondements théoriques

## Règles de décision et hyperparamètres

Cette section rappelle, pour chaque algorithme du cours, la règle de décision et le rôle des hyperparamètres explorés au chapitre suivant.

**Zero-R.** La règle prédit la classe majoritaire du train, ŷ = argmax<sub>c</sub> P(c). Ses probabilités valent les fréquences a priori : sa ROC-AUC vaut 0,5 et son Average Precision la prévalence. Tout modèle utile doit le dépasser sur les métriques de la classe 1, pas sur l’accuracy.

**K plus proches voisins.** Une observation reçoit la classe majoritaire (ou pondérée par 1/d) de ses K voisins selon la distance de Minkowski d<sub>p</sub>(x, z) = (Σ<sub>j</sub> |x<sub>j</sub> − z<sub>j</sub>|<sup>p</sup>)<sup>1/p</sup>, Manhattan pour p = 1, euclidienne pour p = 2. La distance additionne des écarts d’unités différentes : sans mise à l’échelle, DMC (centaines) masquerait l’humidité (dizaines). Nous comparons donc Z-score (x − μ)/σ, Min-Max (x − min)/(max − min) et une échelle robuste (x − médiane)/IQR. Un petit K a une variance élevée (frontière irrégulière) ; un grand K lisse la décision et augmente le biais.

**Arbre de décision.** Chaque nœud choisit la coupure qui maximise la réduction d’impureté. Avec p<sub>k</sub> la part de la classe k dans un nœud, l’entropie vaut H = −Σ<sub>k</sub> p<sub>k</sub> log₂ p<sub>k</sub> et l’indice de Gini G = 1 − Σ<sub>k</sub> p<sub>k</sub>². Le gain d’information d’une coupure est H(parent) − Σ<sub>v</sub> (n<sub>v</sub>/n)·H(v). Un arbre non contraint isole chaque observation (surapprentissage). Le pré-élagage limite la profondeur et l’effectif minimal par feuille ; le post-élagage coût-complexité retient le sous-arbre minimisant R(T) + α·|T|, où |T| est le nombre de feuilles.

**Random Forest.** La forêt moyenne les probabilités de B arbres appris sur des échantillons bootstrap ; à chaque nœud, seule une fraction des variables est candidate (`max_features`). Ces deux sources d’aléa décorrèlent les arbres et réduisent la variance de la moyenne. L’importance d’une variable est la diminution totale d’impureté qu’elle apporte, moyennée sur les arbres.

**Naïve Bayes.** La règle de Bayes donne P(c | x) ∝ P(c)·Π<sub>j</sub> P(x<sub>j</sub> | c) sous l’hypothèse d’indépendance conditionnelle des variables. GaussianNB modélise P(x<sub>j</sub> | c) par une loi normale ; `var_smoothing` ajoute une fraction de la plus grande variance pour stabiliser le calcul. CategoricalNB, appliqué aux variables discrétisées par quantiles, estime P(x<sub>j</sub> = v | c) = (N<sub>c,v</sub> + α)/(N<sub>c</sub> + α·m<sub>j</sub>) : α = 1 correspond au lissage de Laplace, qui évite une probabilité nulle pour une catégorie absente d’une classe. Les fortes corrélations de Spearman entre variables météo (section « Tests statistiques ») violent l’hypothèse d’indépendance : le classement reste exploitable mais les probabilités sont souvent trop extrêmes.

**Machines à vecteurs de support.** Le SVM cherche l’hyperplan de marge maximale : min ½‖w‖² + C·Σ<sub>i</sub> ξ<sub>i</sub> sous y<sub>i</sub>(wᵀφ(x<sub>i</sub>) + b) ≥ 1 − ξ<sub>i</sub>. C arbitre entre largeur de marge et erreurs d’apprentissage. Le noyau k(x, z) = φ(x)ᵀφ(z) rend la frontière non linéaire : linéaire xᵀz, RBF exp(−γ‖x − z‖²), polynomial (γ·xᵀz + r)<sup>d</sup>. Un γ élevé restreint l’influence de chaque vecteur de support et rend la frontière plus irrégulière. Les scores de marge sont convertis en probabilités par la calibration de Platt, apprise par validation croisée interne au train.

**XGBoost.** Le boosting de gradient construit une somme additive de petits arbres F<sub>M</sub>(x) = Σ<sub>m=1</sub><sup>M</sup> η·f<sub>m</sub>(x), où chaque nouvel arbre ajuste le gradient négatif de la perte logistique sur les résidus des arbres précédents. Le taux d’apprentissage η contrôle la contribution de chaque arbre, la profondeur limite les interactions et le nombre d’arbres règle la capacité. La régularisation L1/L2, le sous-échantillonnage des lignes et des colonnes et la pénalité des feuilles réduisent le surapprentissage. La probabilité prédite est σ(F<sub>M</sub>(x)). XGBoost est retenu ici comme représentant du boosting de gradient, avec une grille volontairement réduite.

**AdaBoost.** AdaBoost combine des classifieurs faibles h<sub>m</sub> en repondérant les observations mal classées : w<sub>i</sub> ← w<sub>i</sub>·exp(α<sub>m</sub>·1[y<sub>i</sub> ≠ h<sub>m</sub>(x<sub>i</sub>)]), avec α<sub>m</sub> = ½·ln((1 − ε<sub>m</sub>)/ε<sub>m</sub>) et ε<sub>m</sub> l’erreur pondérée du classifieur. La décision finale est le signe de Σ<sub>m</sub> α<sub>m</sub>h<sub>m</sub>(x). Avec des arbres courts et une perte exponentielle, AdaBoost est sensible aux observations atypiques ; le taux d’apprentissage et le nombre d’arbres règlent le compromis biais-variance.

**Pipeline hermétique et `ColumnTransformer`.** Les 24 entrées sont numériques, mais elles n’ont ni la même unité ni la même échelle. Dans le lot de boosting, chaque pipeline est un `Pipeline` dont la première étape est un `ColumnTransformer([('mesures', Pipeline([...]), features)])` : imputation médiane puis standardisation, ajustées à l’intérieur de chaque pli d’entraînement. La validation 2024 ne participe donc ni au calcul des médianes ni à celui des moyennes et écarts-types. Ce choix répond directement à la remarque du 23 novembre 2026 sur l’absence de `ColumnTransformer` explicite et sur le risque de fuite de données.

**Métriques.** Avec VP, FP, FN, VN : précision = VP/(VP + FP), rappel = VP/(VP + FN), F1 = 2PR/(P + R). Le F1 macro moyenne le F1 des deux classes ; le F1 pondéré les pondère par leurs effectifs. La ROC-AUC est la probabilité qu’un positif reçoive un score supérieur à un négatif ; elle ne dépend pas de la prévalence. L’Average Precision (aire sous la courbe précision-rappel) dépend de la prévalence et se compare donc à celle-ci (0,076 en 2024) ; elle est plus informative que la ROC-AUC quand les positifs sont rares.


\newpage

# Optimisation K-Fold et évaluation sur 2024

## Optimisation K-Fold (K = 5) des six classifieurs

Le benchmark précédent explorait 2 à 6 réglages par modèle avec une validation chronologique, adaptation du K-Fold dont l’acceptation n’était pas confirmée. Pour répondre à l’exigence d’une recherche systématique avec K ≥ 5, un second lot (*src/optimisation.py*, *results/optimisation_kfold/*) reprend les six modèles sans modifier le premier.

**Plis.** `StratifiedGroupKFold` à cinq plis sur les 104 979 lignes du train, avec l’année comme groupe : chaque année est contrôlée une fois, jamais partagée entre apprentissage et contrôle (deux cellules voisines du même jour ont la même météo), et la proportion de détections reste voisine d’un pli à l’autre (23,6 % à 29,6 %). 2024 et 2025 ne sont jamais lus pendant la recherche.

**Prétraitement dans le pipeline.** Imputation médiane, mise à l’échelle (Z-score, Min-Max, robuste ou Yeo-Johnson selon le modèle) et discrétisation sont des étapes du `Pipeline` : elles sont réapprises sur la partie apprentissage de chaque pli. Le choix de la transformation fait partie de la recherche.

**Critère.** L’Average Precision moyenne des cinq plis. La prévalence varie de 13 % à 43 % selon les années du train ; un F1 au seuil 0,50 dépendrait surtout de cette prévalence, alors que l’AP évalue le classement sans seuil. Le seuil est fixé ensuite sur 2024.

{{KF_RECHERCHE}}

Espaces explorés. **K-NN** : K ∈ {5, 15, 31, 51, 101, 201}, Manhattan ou euclidienne, vote uniforme ou pondéré, trois normalisations. **Arbre** : Gini ou entropie, profondeur 4 à illimitée, feuilles de 10 à 200 observations, ccp_alpha ∈ {0 ; 10⁻⁴ ; 10⁻³}, pondération des classes. **Forêt** : 20 tirages parmi 576 combinaisons (100 ou 200 arbres, profondeur, feuilles, fraction de variables, critère, pondération bootstrap). **Naïve Bayes** : GaussianNB (lissage de variance 10⁻¹¹ à 10⁻³, avec ou sans Yeo-Johnson) et CategoricalNB sur 5, 10 ou 20 classes de quantiles avec α ∈ {0,1 ; 1 ; 10}. **SVM** : noyau linéaire (C de 0,01 à 10), RBF (C de 0,1 à 100, γ ∈ {0,01 ; 0,1 ; scale}) et polynomial de degré 2 ou 3, chacun avec Z-score ou Yeo-Johnson ; 10 000 lignes stratifiées par pli à cause du coût quadratique.

**Réglages retenus.** Arbre : Gini, profondeur 16, 200 observations minimum par feuille, ccp_alpha = 10⁻⁴, classes équilibrées. Forêt : 200 arbres, entropie, profondeur 16, 20 par feuille, 50 % des variables par nœud, pondération par échantillon bootstrap. K-NN : K = 201, euclidienne, vote pondéré, Min-Max (voir le paragraphe suivant sur l’extension de la grille). Naïve Bayes : CategoricalNB, 20 classes, α = 0,1. SVM : polynomial de degré 2, C = 1, Yeo-Johnson.

**Extension de la grille K-NN.** K = 201 étant la borne supérieure de la grille, nous avons relancé la même recherche (mêmes plis, même AP, mêmes distances, votes et normalisations) pour K = 301 et 401 (`src/knn_grille_etendue.py`, `results/knn_grille_etendue/`). Meilleure AP K-Fold par valeur de K : 0,5234 (101), 0,5273 (201), **0,5279 (301)**, 0,5278 (401). L’optimum est désormais intérieur à la grille : la courbe monte jusqu’à K ≈ 200 puis forme un plateau. L’écart entre K = 201 et K = 301 (0,0006) est cent fois plus petit que l’écart type entre plis (0,07) ; les deux réglages sont donc équivalents. Le pipeline publié (K = 201) est conservé : le remplacer modifierait le lot gelé dont les scores 2025 sont déjà publiés, sans gain mesurable.

**Pourquoi 10 000 lignes pour le SVM.** Un SVM à noyau résout un problème quadratique dont le coût croît entre n² et n³ avec le nombre n de lignes. Avec le réglage retenu, sur les mêmes cinq plis, nous avons mesuré l’effet du plafond (`src/svm_taille_apprentissage.py`, `results/svm_taille_apprentissage/`) :

| Lignes par ajustement | AP K-Fold (± écart type) | ROC-AUC K-Fold | Temps moyen d’un ajustement |
|---|---:|---:|---:|
| 10 000 | 0,520 ± 0,070 | 0,749 | 3 s |
| 20 000 | 0,525 ± 0,062 | 0,752 | 16 s |
| 40 000 | 0,531 ± 0,063 | 0,755 | 50 s |
| toutes (78 268 à 87 706) | 0,536 ± 0,066 | 0,757 | 239 s |

Passer de 10 000 lignes à toutes les lignes multiplie le temps d’un ajustement par 70 environ pour un gain d’AP de 0,016, quatre fois plus petit que l’écart type entre plis. La grille de 44 candidats × 5 plis aurait demandé plusieurs heures sans plafond, et certains noyaux RBF à C = 100 convergent bien plus lentement. Le sous-échantillon stratifié (jamais appliqué aux lignes de contrôle) garde donc la recherche faisable sans fausser la comparaison. Le gain, modeste mais régulier, indique qu’un SVM final ajusté sur tout le train serait un peu meilleur ; le modèle gelé n’est pas réajusté, car son résultat 2025 est déjà publié.


## Avant et après optimisation

Chaque modèle est aussi évalué avec les paramètres par défaut de scikit-learn, sur les mêmes plis et avec le même prétraitement minimal.

{{KF_AVANT_APRES}}

![Average Precision avant et après optimisation, en validation croisée (barres d’erreur : écart-type sur 5 plis) et sur 2024.](figures/optimisation/avant_apres.png){width=92%}

L’optimisation est surtout utile là où le défaut surapprend : l’arbre non contraint atteint une AP d’apprentissage de 1,00 pour 0,31 en contrôle ; élagué, il passe à 0,58 et 0,50. K-NN gagne 0,13 en passant de K = 5 à K = 201. La forêt, le SVM et Naïve Bayes gagnent 0,02 à 0,03. Sur 2024 le gain se transfère pour l’arbre, K-NN et le SVM, mais l’AP de Naïve Bayes recule de 0,120 à 0,107 : un réglage choisi sur des années à 27 % de positifs ne garantit pas le meilleur classement d’une saison à 7,6 %. Nous ne corrigeons pas ce recul après coup, car ce serait sélectionner sur la validation.

**Les écarts entre modèles sont-ils significatifs ?** Les six modèles optimisés sont mesurés sur les mêmes cinq plis ; cinq valeurs ne permettent pas de vérifier une normalité. Le test de Friedman compare donc leurs rangs par pli.

{{FRIEDMAN}}

χ² de Friedman = 23,2 (5 ddl), p = 0,0003 : au moins un modèle se distingue. Rangs moyens : forêt 1,4, K-NN 2,0, SVM 2,6, arbre 4,0, Naïve Bayes 5,0, Zero-R 6,0. Avec cinq plis, les écarts entre forêt, K-NN et SVM restent du même ordre que leur variabilité entre plis.

## Évaluation multicritère sur 2024 et analyse des erreurs

Chaque modèle est évalué au seuil qui maximise son F1 sur 2024 (grille de pas 0,05). Le tableau rassemble les métriques demandées : accuracy, précision, rappel, F1 de la classe 1, F1 macro et pondéré, ROC-AUC et Average Precision.

{{KF_2024}}

{{KF_ERREURS}}

![Courbes ROC et précision-rappel 2024 des six modèles optimisés. Pointillés : diagonale et prévalence (0,076), qui est aussi la courbe précision-rappel de Zero-R.](figures/optimisation/roc_pr_2024.png){width=94%}

L’accuracy est trompeuse : Zero-R obtient 0,924 au seuil 0,50 en ne détectant aucun feu. Le F1 pondéré est dominé par la classe 0 (92 % des lignes) ; le F1 macro et l’AP rendent mieux compte de la classe rare. Les six modèles ont des ROC-AUC voisines (0,61 à 0,62) et des AP proches de 0,10–0,11 pour une prévalence de 0,076 : la discrimination est réelle mais faible.

**Règle de sélection fixée avant lecture de 2025.** Le modèle à l’AP 2024 la plus élevée est retenu, puis son seuil de F1 maximal. Le SVM polynomial (AP 0,112) au seuil 0,20 est enregistré dans *results/optimisation_kfold/decision.json* au commit cf9d095, avec les empreintes SHA-256 du pipeline, du protocole et du dataset.

![Matrices de confusion 2024 aux seuils fixés sur 2024.](figures/optimisation/confusions_2024.png){width=80%}

**Faux positifs et faux négatifs.** Au seuil 0,20, le SVM retrouve 446 des 643 détections et émet 3 925 fausses alertes. Les fausses alertes ont un profil proche des vraies détections (médianes : 33,7 °C, 48 % d’humidité, FWI 58) : ce sont des journées propices au feu sans allumage observé. Les détections manquées surviennent par temps plus humide et moins sévère (29,1 °C, 64 %, FWI 37), ce qui évoque des brûlages ou des feux d’origine humaine que la météo n’annonce pas. Juillet et août concentrent 65 % des fausses alertes. Pour un service de surveillance, manquer un feu coûte plus qu’une alerte inutile ; un seuil bas privilégie donc le rappel. Le test de McNemar compare ensuite la règle SVM (modèle et seuil) à chacune des autres sur les mêmes cellules-jours :

{{MCNEMAR}}

Toutes les différences sont significatives après correction BH (p < 10⁻²⁷), dans des sens différents : le SVM se trompe moins souvent que l’arbre et K-NN, mais plus souvent que GaussianNB et la forêt, dont les seuils produisent moins d’alertes. McNemar compare des taux d’erreurs globaux, qui récompensent ici les règles prudentes ; il ne remplace pas l’AP comme critère de sélection.


## Encodage explicite des variables qualitatives

Les 24 prédicteurs du protocole sont numériques. Deux variables qualitatives peuvent toutefois en être dérivées sans information nouvelle : le mois, calculé depuis `doy` (calendrier non bissextile, décalage possible d’un jour en année bissextile), et la classe de danger FWI, définie par les bornes européennes EFFIS (5,2 ; 11,2 ; 21,3 ; 38 ; 50). Le mois, nominal, est encodé en One-Hot (12 colonnes) ; la classe de danger, ordinale, est encodée de 0 (« Très faible ») à 5 (« Extrême ») puis ramenée dans [0, 1] pour K-NN et le SVM. Un `ColumnTransformer` applique à chaque groupe son prétraitement : les 24 mesures conservent l’imputation et la transformation du modèle optimisé, les deux nouvelles colonnes reçoivent une imputation par la modalité la plus fréquente puis leur encodeur. Toutes ces étapes sont apprises dans les lignes d’ajustement de chaque pli.

**À quoi sert chaque encodage.** Le mois est *nominal* : juin n’est pas « plus petit » qu’octobre. Le coder 6 ou 10 imposerait à K-NN et au SVM une distance artificielle entre mois, et à l’arbre des coupures du type « mois ≤ 7 » sans sens métier. Le One-Hot donne une colonne binaire par mois : deux jours du même mois sont à distance nulle sur ce groupe, deux mois différents sont tous à la même distance, et Naïve Bayes estime une probabilité de détection propre à chaque mois. La classe de danger FWI est au contraire *ordinale* : « Élevé » est bien plus dangereux que « Faible ». L’encodage ordinal (0 à 5) conserve cet ordre en une seule colonne, ce qu’un One-Hot perdrait, et permet à l’arbre de couper « danger ≥ Élevé ». Exemple sur trois cellules-jours, avec les fonctions de `src/encodage.py` :

| `doy` | `fwi` | Mois | One-Hot du mois (12 colonnes) | Classe FWI | Code ordinal | Après Min-Max (K-NN, SVM) |
|---:|---:|---|---|---|---:|---:|
| 160 | 8,0 | juin | 1 dans `mois_6`, 0 ailleurs | Faible | 1 | 0,2 |
| 213 | 27,0 | août | 1 dans `mois_8`, 0 ailleurs | Élevé | 3 | 0,6 |
| 275 | 55,0 | octobre | 1 dans `mois_10`, 0 ailleurs | Extrême | 5 | 1,0 |

L’ablation compare, pour chaque modèle optimisé, les 24 entrées de référence et les 37 colonnes encodées, sur les cinq mêmes plis K-Fold puis sur 2024 (tableau ci-dessous, figure suivante). Les lignes de référence reproduisent exactement les AP de validation croisée publiées.

{{ENCODAGE}}

![Ablation de l’encodage explicite : AP K-Fold moyenne et écart type par modèle.](results/encodage_kfold/ablation.png){width=58%}

Les écarts ne dépassent pas 0,01 d’AP et restent très inférieurs à la dispersion entre plis (0,07 à 0,10). Naïve Bayes est le seul modèle qui progresse dans les cinq plis (+0,010) : le mois lui apporte probablement une catégorie saisonnière que la discrétisation de `doy` en quantiles ne reproduit pas. Pour les arbres, la forêt, K-NN et le SVM, l’information était déjà accessible par `doy` et `fwi`. L’encodage explicite n’est donc pas retenu dans la décision, qui reste celle gelée au commit `cf9d095` ; ce choix ne s’appuie que sur le train et 2024.

## Sensibilités et limites

À lissage GaussianNB fixé à 1, nous avons réduit les variables sur les cinq mêmes plis, en conservant imputation, échelle et seuil. Le tableau donne la moyenne des scores annuels.

{{ABLATION}}

L’ajout d’historique, d’indices et de végétation améliore peu le F1 moyen par rapport à la météo seule. L’AP moyenne est même supérieure avec les seules mesures du jour. Les variables supplémentaires peuvent être redondantes pour GaussianNB. Cette ablation décrit ce modèle.

Au seuil 0,50, le F1 de GaussianNB tombe de 0,410 en CV à 0,174 en 2024. La fréquence plus faible des détections en 2024 diminue la précision à taux d’erreurs comparables. Le changement de population est une explication plausible et non une décomposition causale de la baisse. Les strates spatiales comprennent des blocs sans positif, où le rappel et la ROC-AUC sont indéfinis.

Pour le SVM au seuil 0,20, le rappel 2024 varie de 0,585 en septembre à 0,941 en août. Le score de Brier vaut 0,110 sur la saison. Les probabilités dépendent de l’échantillonnage et de la calibration interne. Dans l’analyse historique de la régression logistique, permuter FWI ou température moyenne *à l’intérieur des mois* abaisse l’AP d’environ 0,041 et 0,040. Ces perturbations de variables corrélées ne prouvent pas un effet causal. Le bootstrap historique de cellules (300 réplications) donne un intervalle de F1 [0,1655 ; 0,2041] pour la régression logistique sur 2024. Il ne mesure pas l’incertitude d’une saison future.


## Changements entre entraînement et validation

![Climat et part positive de juin à octobre. Les bandes indiquent les quartiles des mesures par mois dans chaque cohorte.](results/post_freeze/development_profiles/comparaison_mensuelle.png){width=94%}

En août, la température maximale médiane est proche dans les deux cohortes (33,5 °C en entraînement et 33,7 °C en 2024). La part des détections passe pourtant de 46,0 % à 10,1 % dans les cellules-jours échantillonnées. Cette comparaison par mois montre pourquoi un changement de prévalence ne se réduit pas à une variation de température. Les blocs de coordonnées d’un degré, les effectifs mesurés et les quantiles se trouvent dans *results/post_freeze/development_profiles/*.

**Erreurs du SVM en 2024 au seuil gelé de 0,20.** Les quartiles de température sont définis sur le train. Les colonnes comptent les vrais positifs, faux positifs, faux négatifs et vrais négatifs par intervalle.

{{TEMPERATURE}}

Dans la tranche la plus chaude, le modèle retrouve 244 des 248 détections, avec 2 015 fausses alertes. Dans la plus fraîche, il en retrouve 10 sur 73. La saison, la géographie et les autres variables liées à la chaleur peuvent contribuer à ces écarts. L’analyse décrit une seule saison de validation.


\newpage

# Test final sur 2025

## Du choix sur 2024 au résultat final sur 2025

Le SVM au seuil 0,20 obtient un F1 de 0,176646 sur la validation utilisée pour le sélectionner. Au seuil 0,35, il obtenait 0,175832. Malgré ces F1 proches, descendre de 0,35 à 0,20 retrouve 216 détections supplémentaires pour 2 216 fausses alertes supplémentaires. Le modèle de 3 500 observations a été conservé à l’identique, avec vérification des empreintes SHA-256 de l’artefact, de la configuration et du CSV avant l’évaluation.

**Validation 2024, 643 détections sur 8 423 observations.** Les trois seuils proviennent du protocole.

{{ALERTES}}

Pour les 1 258 scores de la tranche ]0,4 ; 0,5], le score moyen atteint 44,7 % et la fraction positive observée 10,3 %. Cette comparaison décrit la fiabilité sur la saison ayant servi à la sélection. Une calibration indépendante demanderait une autre cohorte de développement.

**Test final 2025, résultat publié au seuil gelé de 0,20.**

{{TEST}}

![Détections et alertes du SVM gelé, seuil 0,20. Source : évaluation finale 2025.](docs/confusion_2025.png){width=47%}

Sur 100 alertes émises, environ 16 correspondent à une détection étiquetée. Le résultat concerne la population échantillonnée. À titre de repère descriptif, annoncer une détection sur chaque ligne donnerait un F1 de 0,234 contre 0,263 pour le SVM.

Sur 8 467 lignes, le résultat final comprend **900 vrais positifs, 222 faux négatifs, 4 814 faux positifs et 2 531 vrais négatifs**. La hausse du F1 intervient dans un échantillon comptant davantage de positifs (13,3 %). La ROC-AUC reste modeste. Cette expérience soutient une classification rétrospective exploratoire. Une alerte opérationnelle demanderait des mesures connues à l’avance, une évaluation prospective et une estimation des coûts des erreurs.


## Test final 2025 de la décision K-Fold

*src/final_evaluation_kfold.py* refuse d’ouvrir 2025 si la décision diffère de sa version enregistrée dans Git ou si une empreinte a changé. Les cinq autres modèles sont évalués à leur seuil 2024 à titre descriptif ; aucun choix n’en découle.

{{KF_2025}}

![Courbes ROC et précision-rappel 2025, modèles et seuils figés.](figures/optimisation/roc_pr_2025.png){width=94%}

Le SVM K-Fold retrouve 776 des 1 122 détections avec 3 708 fausses alertes (précision 0,173, rappel 0,692, F1 0,277, ROC-AUC 0,632, AP 0,187). Par rapport à la première décision, il émet 1 106 fausses alertes de moins pour 124 détections retrouvées de moins, et ses mesures sans seuil progressent (ROC-AUC +0,022, AP +0,009). Sur 2025 il obtient aussi l’AP la plus élevée des six, ce qui suggère que le critère de sélection s’est transféré ; les écarts restent toutefois de l’ordre de 0,01. Le F1 plus élevé qu’en 2024 vient surtout de la prévalence (13,3 % contre 7,6 %).


\newpage

# Benchmark complémentaire : XGBoost et AdaBoost

## Objectif et protocole hermétique

Le retour du 23 novembre 2026 demandait d’ajouter XGBoost et AdaBoost au benchmark, avec une matrice de confusion normalisée et une courbe précision-rappel. Ce lot est volontairement séparé du benchmark gelé : aucun fichier de `results/benchmark_final/`, `results/test_final/` ou `config/protocole.json` n’est réécrit, et 2025 n’est pas ouvert. Le code et les artefacts se trouvent dans `src/boosting_benchmark.py` et `results/boosting/benchmark/`.

Chaque famille est un `Pipeline` dont la première étape est un `ColumnTransformer` : imputation médiane puis standardisation des 24 mesures, ajustées dans chaque pli chronologique. Les cinq plis reprennent les années 2019 à 2023 ; chaque année est contrôlée entière et l’apprentissage ne contient que les années antérieures. Quatre réglages par famille sont comparés par F1 moyen sur les plis. Le seuil 0,50 est appliqué à la validation 2024, sans réglage sur cette saison.

{{BOOST_CV}}

## Résultats sur 2024

{{BOOST_SCORES}}

{{BOOST_CONFUSIONS}}

La matrice normalisée par ligne complète les effectifs bruts : elle donne la part des décisions prises pour chaque classe réelle.

{{BOOST_NORMALISEES}}

![Courbes ROC et précision-rappel 2024 des deux modèles de boosting. Pointillés : diagonale ROC et prévalence (0,076).](figures/boosting/roc_pr_2024.png){width=94%}

![Matrices de confusion normalisées par ligne, validation 2024 au seuil 0,50. Les effectifs sont entre parenthèses.](figures/boosting/confusions_normalisees_2024.png){width=94%}

Au seuil 0,50, XGBoost obtient un F1 de 0,122, une AP de 0,108 et une ROC-AUC de 0,619 ; AdaBoost un F1 de 0,128, une AP de 0,101 et une ROC-AUC de 0,615. Les deux modèles retrouvent environ 13 % des 643 détections, avec une spécificité supérieure à 91 %. Le score de Brier est meilleur pour XGBoost (0,118) que pour AdaBoost (0,178), ce qui signale une calibration moins bonne de ce dernier.

## Lecture et limites

Les courbes précision-rappel restent proches de la prévalence (0,076) et l’AP ne dépasse pas 0,108 : le signal capté est réel mais faible, comme pour les six modèles du benchmark principal. XGBoost et AdaBoost ne battent pas le SVM gelé, dont l’AP 2024 vaut 0,112 et dont le seuil 0,20 retrouve 446 détections. Le seuil commun de 0,50 pénalise le rappel des deux modèles ; un seuil plus bas augmenterait le rappel au prix de nombreuses fausses alertes, et le choisir sur 2024 reviendrait à sélectionner sur la validation. La décision gelée reste donc le SVM au seuil 0,20.

Ce comparatif remplit néanmoins l’objectif méthodologique : il vérifie que deux familles de boosting, souvent performantes sur de grands jeux tabulaires, ne dominent pas ici un jeu de 24 variables corrélées, déséquilibré et soumis à un changement de prévalence entre 2012–2023 et 2024. Les pipelines sont sérialisés, les scores de validation sont reproduits à 10⁻⁶ près par les tests et les deux modèles sont disponibles dans Model Arena et Prediction Studio.


\newpage

# Interprétation des modèles

## Contributions SHAP d’une observation

La page SHAP explique le score de la classe avec détection. Le point de départ est le score moyen du modèle sur un fond de vingt observations complètes du train. Une contribution positive augmente le score par rapport à cette référence. Le graphique individuel en cascade relie la base au score obtenu pour la cellule-jour. La vue globale résume l’amplitude et le sens des contributions sur des observations complètes de validation 2024.

![Explications de scores dans la page SHAP de Wildfire Atlas.](docs/captures/shap-integration.png){width=86%}

Pour l’arbre et la forêt, TreeExplainer calcule les contributions en tenant compte de la structure des arbres et du fond choisi, en espace de probabilité. Pour les huit autres pipelines, deux permutations des variables et leurs parcours inverses approximent les contributions. La somme peut restituer le score avec précision alors que la répartition entre variables dépend des permutations. [Méthode de Shapley appliquée aux prédictions](https://arxiv.org/abs/1705.07874).

Sur 25 observations de validation tirées avec la graine 42, l’écart absolu maximal entre le score positif et la base augmentée des contributions atteint 6,78 × 10⁻⁸ pour l’arbre, 1,80 × 10⁻⁸ pour la forêt, 5,96 × 10⁻⁸ pour XGBoost et au plus 3,33 × 10⁻¹⁶ pour les sept autres pipelines ; aucun écart ne dépasse 10⁻⁷. Les 25 observations ne contiennent qu’une détection, et le fond en contient quatre. Un classement global sur cet échantillon possède donc une portée limitée. Les températures corrélées partagent de l’information et le masquage peut combiner des valeurs peu plausibles. Ces contributions décrivent la réponse du modèle à la référence choisie.


## Importance des variables par permutation

L’importance par permutation mesure la baisse d’Average Precision sur la validation 2024 quand on mélange une seule variable, les autres restant intactes (cinq répétitions, graine 42). Contrairement à l’importance d’impureté, elle s’applique à tout modèle, y compris au SVM retenu. Le calcul est postérieur au gel et ne modifie aucune décision (`python -m src.interpretation --output results/interpretation`).

![Baisse moyenne de l’AP 2024 quand une variable est permutée (12 premières variables, barres d’erreur = écart-type sur 5 permutations).](figures/optimisation/importance_permutation.png){width=92%}

Pour le SVM, la température moyenne domine (baisse d’AP de 0,024 ± 0,001), suivie du vent moyen (0,013), de l’indice de sécheresse DC (0,012), du déficit de pression de vapeur maximal (0,012) et du jour de l’année (0,011). La forêt optimisée dépend surtout de l’humidité moyenne (0,005) et du jour de l’année (0,003). Plusieurs variables de la forêt ont une importance négative (vent maximal −0,008, température minimale −0,006) : les mélanger améliore légèrement l’AP de 2024. Ce signe traduit des relations apprises sur 2012–2023 qui ne se transfèrent pas à 2024, cohérent avec les changements de distribution entre l’entraînement et 2024 décrits au chapitre 4. Les variables très corrélées (températures, indices FWI) se partagent l’information : en permuter une seule sous-estime l’importance du groupe.

## Règles lisibles d’un arbre de profondeur 3

Un arbre de profondeur 3 (au moins 500 observations par feuille, classes équilibrées) est appris sur le train pour donner des règles qu’un forestier peut lire. La part de détections affichée est mesurée sur le train dans chaque feuille.

| Règle | Part de détections | Cellules-jours |
|---|---:|---:|
| FWI ≤ 13,5 et VPD max ≤ 1,3 kPa | 2,3 % | 6 995 |
| FWI ≤ 13,5 et VPD max > 1,3 kPa | 7,5 % | 4 811 |
| 13,5 < FWI ≤ 30,7 et jour ≤ 205 (jusqu’au 24 juillet) | 5,7 % | 6 171 |
| 13,5 < FWI ≤ 30,7 et jour > 205 | 19,2 % | 11 748 |
| FWI > 30,7, DC ≤ 535 et NDVI ≤ 0,4 | 21,0 % | 6 581 |
| FWI > 30,7, DC ≤ 535 et NDVI > 0,4 | 11,8 % | 8 842 |
| FWI > 30,7, DC > 535 et NDVI ≤ 0,3 | 32,0 % | 33 428 |
| FWI > 30,7, DC > 535 et NDVI > 0,3 | 46,8 % | 26 403 |

L’indice FWI forme la première coupure, puis la sécheresse de fond (DC) et la saison. La part de détections passe de 2,3 % dans la feuille la plus humide à 46,8 % lorsque le FWI et le DC sont élevés. Sur 2024, cet arbre atteint une AP de 0,093 et une ROC-AUC de 0,592, en dessous du SVM retenu (AP 0,112). Il sert à expliquer le signal, pas à décider.

\newpage

# Application, contributions et reproduction

## Espaces de Wildfire Atlas

![Wildfire Atlas. La carte regroupe les cellules-jours observées par cellule.](docs/interface-bureau.png){width=78%}

Command Center synthétise la couverture. Data Explorer partage les filtres entre statistiques descriptives, données manquantes, histogramme/KDE, fréquences, corrélations et export. Geo Intelligence contrôle les coordonnées. Model Arena rattache scores, courbes et matrices à leurs fichiers d’expérience. Prediction Studio recalcule la classe et la probabilité à chaque modification, sans bouton : trois scénarios tirés d’observations réelles du train initialisent le formulaire, les huit variables les plus influentes (importance par permutation du SVM) sont réglables par curseur, et deux panneaux optionnels comparent les six modèles K-Fold sur la même saisie et tracent la probabilité en fonction d’une variable. Model Arena présente les fausses alertes par mois et par seuil en 2024 pour le modèle retenu, puis le résultat publié de la décision K-Fold sur 2025 dans une vue distincte ; la première décision n’y figure qu’en historique. Key Findings résume cinq constats chiffrés lus dans les résultats publiés, et Team affiche les rôles et la matrice des contributions. Le studio accepte également un CSV de 24 mesures par ligne et exporte les scores dans l’ordre du fichier. Scientific Insights présente le protocole, les tests appariés et un onglet consacré aux tests de Shapiro–Wilk, Mann–Whitney, khi-deux, Kruskal–Wallis et Spearman. Model Arena comporte une vue « Optimisation K-Fold (K = 5) » : avant/après, tableau multicritère, courbes ROC et précision-rappel, matrice de confusion à seuil réglable, erreurs par mois, Friedman, McNemar et test 2025. Les six pipelines optimisés et les deux pipelines de boosting sont utilisables dans Prediction Studio avec leur seuil 2024.

L’application couvre les quatre volets analytiques demandés : contrôle qualité (types, doublons, valeurs manquantes), EDA interactif (distributions, fréquences, corrélations, KDE), validation statistique formelle (Shapiro–Wilk, Mann–Whitney, khi-deux, Kruskal–Wallis, Spearman) et benchmark avec inférence par lot (Model Arena, Prediction Studio, import CSV et export des scores). Les dix pipelines sont exposés dans Model Arena ; XGBoost et AdaBoost y affichent leur courbe précision-rappel et leur matrice de confusion normalisée.

IASD17 a livré l’explicabilité SHAP, les bandes de score et son parcours de prédiction par lot. SIAD03 a intégré et vérifié ces fonctionnalités avec le contrat commun. Le dépôt collectif apporte les observations, le cadrage et un arbre historique. Le lot SIAD03 comprend audit, nettoyage, statistiques, EDA, Zero-R/NB et interface. La branche d’intégration SIAD03 ajoute les recherches K-NN, SVM, forêt et arbre compatible, le gel du modèle et ce rapport, avec assistance de développement. Le lot secondaire K-NN et ACP est attribué à IASD12 dans l’historique Git.

Depuis la racine, installer `requirements-dev.txt` sous Python 3.12. Lancer `python -m pytest -q` puis `python -m streamlit run src/app.py`. La commande `python -m src.models --output results/local_runs/benchmark` répète le développement dans un dossier neuf. Le README décrit la reproduction séparée du test gelé et de ce PDF. Les prédictions, paramètres par pli, versions et empreintes sont disponibles dans *results/benchmark_final/*.

La commande `python -m src.optimisation --output results/local_runs/kfold` reproduit le lot K-Fold (environ 1 h 30 sur quatre cœurs) ; `python -m src.statistical_tests data --output …` et `models --output …` reproduisent les tests. Le lot de boosting se rejoue avec `python -m src.boosting_benchmark --output results/local_runs/boosting` (environ 4 min), puis `python -m src.boosting_figures` régénère les deux figures. Le PDF se reconstruit avec `PANDOC_PDF_ENGINE=weasyprint python -m src.build_report` et se contrôle avec `python -m src.build_report --verify`.

\newpage

# Conclusion et perspectives

**Ce que montre l’étude.** Les six classifieurs du cours ont été optimisés par GridSearchCV ou RandomizedSearchCV avec un K-Fold à cinq plis groupés par année, puis comparés sur 2024 avec les mêmes métriques. L’optimisation améliore nettement l’arbre et K-NN en validation croisée ; elle apporte un gain plus modeste à la forêt, au SVM et à Naïve Bayes. Le test de Friedman confirme que les écarts entre modèles ne sont pas dus au hasard des plis, tandis que les écarts entre les meilleurs modèles sur 2024 restent de l’ordre de 0,01 d’AP. Le SVM polynomial gelé au seuil 0,20 retrouve 69 % des détections de 2025, au prix de 3 708 fausses alertes. Le benchmark complémentaire XGBoost/AdaBoost, avec prétraitement hermétique et seuil commun 0,50, ne dépasse pas le SVM : AP 0,108 et 0,101 contre 0,112, F1 0,122 et 0,128. La matrice normalisée montre que les deux modèles retrouvent environ 13 % des détections. Ce résultat négatif est informatif : le boosting ne compense ni le faible signal ni le changement de prévalence.

**Ce qui limite la portée.** La validation 2024 a une prévalence (7,6 %) très différente du train (13 % à 43 % selon l’année), et les relations apprises se transfèrent mal d’une saison à l’autre, comme le montrent les importances négatives de la forêt. Les cellules voisines d’un même jour partagent la même météo : les observations ne sont pas indépendantes et les p-values sont optimistes. La météo du jour observé est utilisée, ce qui interdit une lecture prévisionnelle directe.

**Réponses aux questions de recherche.** *Q1* : oui, l’humidité, le déficit de pression de vapeur, la température et les indices FFMC/FWI diffèrent nettement (effets moyens de Mann–Whitney, |r| ≈ 0,34–0,36), alors que le vent a un effet négligeable ; le mois et le quartile de FWI sont associés à la cible (V de Cramér 0,27). *Q2* : l’optimisation apporte un gain significatif aux modèles qui surapprennent ou sous-lissent par défaut (arbre +0,18 d’AP CV, K-NN +0,13) et un gain modeste aux autres ; le test de Friedman rejette l’égalité des six modèles. *Q3* : la règle gelée atteint sur 2025 un rappel de 0,692 pour une précision de 0,173 (AP 0,187 contre 0,133 pour le hasard) : utile pour cibler la surveillance, insuffisante pour une alerte autonome. *Q4* : température moyenne, vent, sécheresse profonde (DC) et VPD dominent l’importance par permutation, ce qui est cohérent avec la physique du feu ; le vent, d’effet négligeable en analyse univariée, devient utile combiné aux autres variables.

## Limites et considérations éthiques

- **Cible imparfaite.** Une détection satellitaire n’est pas un incendie confirmé et une absence de détection n’est pas une absence de feu (nuages, petits feux, passages du satellite).
- **Échantillon construit.** Les négatifs sont échantillonnés par le producteur : les taux observés ne sont pas ceux du territoire et la probabilité affichée n’est pas un risque absolu.
- **Dépendances.** Les cellules voisines d’un même jour partagent la météo ; les p-values sont optimistes et les tailles d’effet sont l’information principale.
- **Test ouvert deux fois.** La saison 2025 a servi à évaluer deux décisions successives ; les deux résultats sont publiés et aucun choix n’a été fait à partir de 2025.
- **Usage responsable.** L’outil sert l’analyse rétrospective. Une fausse alerte mobilise des moyens, une détection manquée peut coûter des vies : le seuil d’un usage réel doit être fixé avec les services de protection civile, et le modèle ne doit pas servir à stigmatiser des communes ou des populations.

**Perspectives.** Une utilisation opérationnelle demanderait des prévisions météorologiques au lieu des observations du jour, une validation sur plusieurs saisons futures, un seuil choisi avec les gestionnaires selon le coût réel d’une détection manquée, et un suivi de la dérive des variables d’une année à l’autre.

## Références

[Cahier du mini-projet](https://github.com/hosniadilemp-a11y/DataMiningProjectPage) · [Dictionnaire du producteur](https://github.com/Abdelmalek05/fire-detection-model/blob/0755f4e47f54a9e582b4f53d28f2a610098bbf1c/docs/DATASET.md) · [Jeu de données](https://www.kaggle.com/datasets/abdelmaleknedjar/algeria-wildfire-risk-121k-labelled-cell-days) · [Validation croisée scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html) · [XGBoost](https://arxiv.org/abs/1603.02754) · [AdaBoost](https://doi.org/10.1006/jcss.1997.1504) · [Test binomial exact SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) · [Kruskal–Wallis SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html). Données sous CC BY 4.0, attributions complètes dans *docs/SOURCES.md*.

# Annexe — Première étude : validation chronologique

## Évaluation chronologique

Le train couvre 2012–2023. Chaque pli interne valide une année entière de 2019 à 2023 et n’apprend que sur les années antérieures. Cette adaptation du K-Fold demandé empêche l’apprentissage sur des années futures. Son acceptation pédagogique reste à confirmer. Le choix interne maximise le F1 moyen de la classe 1 à seuil 0,50. Imputation médiane, standardisation et pondérations sont apprises sur le sous-ensemble d’apprentissage de chaque pli.

La validation 2024 compare ensuite les six modèles et les seuils 0,20, 0,35 et 0,50 par F1. À égalité, priorité au seuil le plus élevé puis à l’ordre alphabétique. La règle et les candidats étaient fixés avant cette comparaison. L’examen historique répété de 2024 limite l’indépendance de toute estimation sur cette saison. L’artefact gagnant et son seuil ont été gelés dans Git avant l’ouverture de 2025. Aucun réajustement sur 2012–2024.


## Qu’apprend-on avec un K-Fold classique ?

Après le gel, nous avons exécuté GridSearchCV avec KFold à cinq plis mélangés (graine 42) sur les 104 979 lignes du train. Les six grilles, budgets d’apprentissage, pipelines et seuil de 0,50 sont ceux du benchmark. Chaque ligne participe une fois à la validation mélangée. Pour comparer les découpages, le tableau reprend pour chaque modèle les paramètres déjà gelés. Les deux premières colonnes donnent les F1 moyens sur les parties apprentissage et validation du KFold. La dernière reprend les validations annuelles du protocole principal.

{{KFOLD}}

Pour la forêt, le F1 en validation mélangée atteint 0,563 contre 0,430 en validation chronologique. L’écart va dans l’autre sens pour le SVM. Les plis mélangés partagent des années entre apprentissage et validation, y compris des mesures postérieures aux observations classées. Ils estiment la classification de lignes tirées de ce même ensemble de saisons. Le protocole principal mesure le transfert à une année ultérieure. La composition des cohortes et parfois les tailles d’apprentissage changent aussi. Les différences observées ne permettent pas d’isoler un biais unique.

L’écart apprentissage–validation de K-NN (environ 0,073) suggère une sensibilité aux observations d’apprentissage. GaussianNB obtient environ 0,507 des deux côtés. Des scores proches ne prouvent ni l’absence de sous-apprentissage ni la généralisation à un autre climat. Aucune décision de modèle ou de seuil ne découle de ce diagnostic.

## Expérience secondaire K-NN et ACP

Les deux notebooks du lot secondaire utilisent 25 entrées, dont la normale NDVI présente dans leurs listes locales. Le benchmark utilise 24 entrées. Dans un environnement distinct avec scikit-learn 1.9.0, la chaîne imputation, échelle, ACP à 95 % et K-NN avec 2 001 voisins a été rechargée. Ses 12 composantes donnent une Average Precision de 0,105225 sur les 8 423 lignes de 2024. Les notebooks reproduisent 0,1046 sans ACP et 0,1049 avec la rétention de 90 %. L’AP mesure ici la somme des précisions pondérées par les gains de rappel. Plusieurs réglages ont été examinés sur 2024. Le léger écart observé demande confirmation. Le modèle officiel, son schéma et sa décision restent ceux gelés avant 2025.


## Variabilité entre saisons

{{PLIS}}

Chaque colonne annuelle donne le F1 obtenu en validant sur cette seule année au seuil 0,50. La moyenne accorde le même poids à chaque saison. L’écart-type décrit les cinq scores observés. Il ne constitue pas un intervalle de confiance. La population de cellules et la fréquence des positifs varient entre saisons. Ces différences peuvent modifier le F1 même avec les mêmes hyperparamètres.

## Effet du nombre de lignes

{{TAILLES}}

Expérience complémentaire postérieure au gel. Chaque taille utilise trois tirages stratifiés (42, 43 et 44), les paramètres publiés et la validation 2024 entière. Les temps sont des moyennes en secondes. La dispersion décrit ici les tirages sur une même saison. La calibration interne du SVM utilise les observations du sous-ensemble d’apprentissage, sans contrainte chronologique interne. Les cinq plis externes restent chronologiques. Ces mesures ne modifient aucune décision publiée.


## Six familles et coût de recherche

**Zero-R** apprend la classe majoritaire et constitue le point de comparaison sans hyperparamètre. **GaussianNB** combine des distributions conditionnelles gaussiennes. Les corrélations météo fragilisent son hypothèse d’indépendance. Le lissage de variance explore 14 valeurs de 10⁻¹² à 10. La sélection retient 1. Le lot historique à sept candidats obtenait un F1 2024 de 0,176681 contre 0,173585 dans la grille étendue.

**K-NN** vote à partir des distances entre observations standardisées. Les configurations comparent 15/45 voisins, les distances Manhattan/euclidienne et les poids uniformes/inverses. Le réglage retenu est 15 voisins euclidiens à poids uniformes. **SVM** ajuste une séparation de marge maximale et convertit les marges en scores probabilistes par calibration interne aux données d’apprentissage. Les six configurations explorent linéaire, RBF et polynomial de degré 2 avec régularisation et gamma. Le gagnant interne est linéaire, C = 0,1.

**L’arbre** sépare les observations par seuils. Quatre configurations combinent Gini/entropie avec profondeur, taille des feuilles et élagage. Le nouvel arbre retient Gini, profondeur 10, minimum 80 par feuille et alpha 0,0002. Il remplace l’artefact historique scikit-learn 1.9.1 dans l’interface. **La forêt** moyenne plusieurs arbres bootstrap et échantillonne les variables aux divisions. Trois configurations comparent nombre d’arbres, profondeur, feuilles, fraction de variables et pondération. La sélection retient 32 arbres, profondeur 10, minimum 50 par feuille, fraction 0,4 et classes équilibrées.

Les grilles sont limitées pour maîtriser le coût. Chaque pli d’apprentissage et ajustement final de K-NN est plafonné à 12 000 lignes, celui de SVM à 3 500, tirées de façon stratifiée avec graine 42. Les autres modèles utilisent tout le train autorisé. Les cohortes de validation restent entières. Les résultats ne caractérisent pas un SVM ou un K-NN ajusté sur 104 979 lignes.

{{COUTS}}

Recherche = temps mural pour la grille complète. Ajustement = entraînement final seul. Scores = prédiction des 8 423 lignes. Les temps dépendent de la machine.


## Comparaison sur 2024

Chaque ligne utilise la même cohorte et le seuil 0,50. L’accuracy équilibrée moyenne sensibilité et spécificité. L’Average Precision (AP) pondère la précision par les gains de rappel, selon la définition non interpolée de scikit-learn.

{{SCORES}}

{{CONFUSIONS}}

![Discrimination sur les scores de validation. Les pointillés indiquent la diagonale ROC et la prévalence pour la précision-rappel.](results/benchmark_final/courbes_2024.png){width=94%}

Les deux modèles supplémentaires, régression logistique et HistGradientBoosting, conservent leurs lots de 2024 (F1 respectifs 0,1847 et 0,1673 à 0,50). La sélection finale était limitée aux six modèles requis. Zero-R dépasse 92 % d’accuracy en prédisant toujours zéro et manque les 643 positifs. L’arbre et la forêt pondérés améliorent le rappel, avec davantage de fausses alertes.

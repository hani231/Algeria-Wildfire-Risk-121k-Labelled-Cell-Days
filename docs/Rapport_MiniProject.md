---
title: "Wildfire Atlas"
subtitle: "Classification rétrospective des détections d’incendie en Algérie et dans les cellules voisines"
author:
  - "Équipe PROJ-IASD12 · membres IASD12, IASD17 et SIAD03"
date: "Cours de Data Mining (Fouille de Données) · Année académique 2026/2027 · Parcours A, classification supervisée · Décembre 2026"
abstract-title: "Résumé"
abstract: |
  Une détection satellitaire d’incendie peut-elle être reconnue à partir de la météo du jour, de la sécheresse accumulée, de la végétation et de la saison ? Nous comparons les six classifieurs du cours sur 121 869 cellules-jours, de juin à octobre, de 2012 à 2025. Les réglages viennent d’une recherche par GridSearchCV ou RandomizedSearchCV en K-Fold (K = 5) groupé par année sur 2012–2023. Le modèle et son seuil sont choisis sur 2024, puis mesurés sur 2025. Le SVM polynomial retenu retrouve 776 des 1 122 détections de 2025 (rappel 0,692), avec une précision de 0,173 et une Average Precision de 0,187, contre 0,133 pour le hasard. Le signal est réel mais faible, et les écarts entre les meilleurs modèles restent dans l’incertitude d’une saison. L’étude est rétrospective : elle ne constitue pas un système d’alerte.

  Application en ligne : [wildfire-atlas-algerie.streamlit.app](https://wildfire-atlas-algerie.streamlit.app)
geometry: "a4paper,margin=21mm"
fontsize: 11pt
colorlinks: true
lang: fr
toc-title: "Table des matières"
---

# Introduction

## Contexte et problématique

En Algérie, les feux se concentrent sur la frange nord du pays, la plus boisée. Ils surviennent surtout en été, après les pluies de l’automne au printemps qui font pousser le combustible [\[1\]](#ref-1). De 1985 à 2010, 42 555 feux de forêt y ont parcouru 910 640 hectares [\[2\]](#ref-2). En août 2021, une vague d’incendies, surtout en Kabylie, avait déjà fait 65 morts, dont 28 militaires, au 11 août [\[3\]](#ref-3).

Les satellites repèrent ces feux après leur départ. La météo, la sécheresse et l’état de la végétation sont au contraire mesurés partout, chaque jour. D’où la question de ce projet :

> **Dans quelle mesure la météo du jour, la sécheresse accumulée, la végétation et la saison distinguent-elles une cellule-jour avec détection satellitaire d’une cellule-jour sans détection, et cette distinction tient-elle sur une saison jamais vue ?**

Trois difficultés rendent la réponse délicate. La fréquence des détections change beaucoup d’une année à l’autre : de 13 % à 43 % dans l’entraînement, 7,6 % en 2024, 13,3 % en 2025. Des cellules voisines observées le même jour partagent la même météo, ce qui fausse une validation croisée tirée au hasard. Enfin, plusieurs colonnes du fichier décrivent la détection elle-même et donneraient la réponse au modèle.

## Travaux voisins

La revue de Jain et al. [\[4\]](#ref-4) recense 300 publications d’apprentissage automatique sur les feux jusqu’à fin 2019. Forêts aléatoires, MaxEnt, réseaux de neurones, arbres de décision et SVM y sont parmi les méthodes les plus employées ; trois d’entre elles figurent dans notre comparaison. En Algérie, Abid et Izeboudjen [\[5\]](#ref-5) appliquent un arbre de décision à des observations de Béjaïa et de Sidi Bel-Abbès. Sur les 244 observations de ces deux régions, de juin à septembre 2012, Zaidi [\[6\]](#ref-6) compare un réseau de neurones à la régression logistique, aux K plus proches voisins, au SVM et à la forêt, et annonce une exactitude de 0,967 ± 0,026 en validation croisée stratifiée à dix plis.

Ces scores ne se comparent pas aux nôtres. Avec une seule saison, des plis tirés au hasard placent des journées voisines des deux côtés de la séparation. Roberts et al. [\[7\]](#ref-7) montrent qu’une validation croisée aléatoire sous-estime l’erreur lorsque les données sont structurées dans le temps ou l’espace, et recommandent des blocs. Nous travaillons donc sur 1 423 cellules et quatorze saisons, gardons chaque année entière dans un seul pli et mesurons la performance sur des saisons postérieures. Nous excluons aussi toute variable issue de la détection, car une fuite de la cible produit des scores qui ne se reproduisent pas en usage réel [\[8\]](#ref-8). Nos scores plus bas mesurent une tâche plus difficile : reconnaître une saison nouvelle.

## Questions de recherche et démarche

- **Q1.** Quelles variables météorologiques, d’indices FWI et de végétation diffèrent significativement entre cellules-jours avec et sans détection ?
- **Q2.** Quel gain l’optimisation des hyperparamètres par K-Fold apporte-t-elle à chacun des six classifieurs, et les écarts entre modèles sont-ils significatifs ?
- **Q3.** Quelle performance la règle choisie sur 2024 atteint-elle sur la saison 2025, jamais utilisée pour choisir une variable, un modèle ou un seuil ?
- **Q4.** Quelles variables portent les décisions du modèle retenu, et ces explications sont-elles cohérentes avec la physique du feu ?

<figure class="demarche"><div class="etapes"><div><b>1. Données</b>Audit, valeurs manquantes et extrêmes, colonnes de fuite exclues<i>chapitre 2</i></div><div><b>2. Exploration</b>Distributions, corrélations et tests statistiques sur 2012–2023<i>chapitre 2</i></div><div><b>3. Optimisation</b>Six classifieurs, K-Fold (K = 5) par années entières<i>chapitres 3 et 4</i></div><div><b>4. Choix</b>Modèle et seuil fixés sur 2024, puis gelés dans Git<i>chapitre 4</i></div><div><b>5. Test</b>Mesure de la décision gelée sur 2025<i>chapitre 5</i></div></div><figcaption>Démarche de l’étude. Le boosting, l’interprétation et l’application occupent les chapitres 6 à 8 ; le chapitre 9 répond aux questions et discute les limites.</figcaption></figure>

## Principaux résultats

L’optimisation (1 860 ajustements) améliore surtout l’arbre (+0,18 d’AP en validation croisée) et K-NN (+0,13). Sur 2024, le SVM polynomial obtient l’AP la plus élevée des six modèles, 0,112 pour une prévalence de 0,076 ; cet écart avec la forêt, K-NN ou Naïve Bayes ne dépasse pas l’incertitude d’une saison. Au seuil 0,20, il retrouve 776 des 1 122 détections de 2025 avec 3 708 fausses alertes : précision 0,173, rappel 0,692, F1 0,277, ROC-AUC 0,632 et AP 0,187. XGBoost et AdaBoost ne font pas mieux sur 2024, même si XGBoost obtient la meilleure AP en validation croisée (0,544). La température moyenne, le vent moyen et la sécheresse profonde (DC) sont les variables qui comptent le plus dans ses décisions.

**Deux décisions, deux ouvertures de 2025.** La saison 2025 a servi à évaluer deux décisions successives, chacune gelée dans Git avant ouverture : celle d’une première étude plus réduite, conservée en annexe, puis celle de l’étude principale. Les deux résultats sont publiés au chapitre 5.

## Protocole et suites du retour du 23 novembre 2026

**Réponse au retour.** Pipeline hermétique et `ColumnTransformer` : chapitres 3, 4 et 6 ; XGBoost/AdaBoost, matrice normalisée et courbe précision-rappel : chapitre 6 ; quatre volets analytiques de l’interface : chapitre 8 ; Kruskal–Wallis : chapitre 2.

**Règles du protocole.** Cible `label` ; apprentissage 2012–2023, sélection 2024, test final 2025. `split`, `sample_kind`, `n_detections` et `max_frp` décrivent la détection elle-même et sont exclus des prédicteurs ; tout prétraitement est appris dans les plis d’apprentissage et aucun choix ne s’appuie sur 2025.

# Données, exploration et tests statistiques

## Données et unités

Le fichier compte 121 869 lignes, 37 colonnes et 1 423 cellules de 0,1°. Il couvre juin à octobre de 2012 à 2025. Le rectangle d’étude inclut des cellules marocaines, tunisiennes et espagnoles. Nous conservons la population d’origine. Le producteur assemble détections VIIRS [\[9\]](#ref-9), météo ERA5-Land [\[10\]](#ref-10) via Open-Meteo et indices MODIS/Terra MOD13Q1 v061 [\[11\]](#ref-11). Les indices de feu suivent le système canadien FWI [\[12\]](#ref-12).

::: {.tableau}

| Partition | Années | Cellules-jours | Avec détection | Usage |
|:--------------|:-----------|-------------:|------------------:|:--------------------------------------------|
| Entraînement | 2012–2023 | 104 979 | 28 586 (27,2 %) | Tests statistiques et réglage en K-Fold |
| Validation | 2024 | 8 423 | 643 (7,6 %) | Choix du modèle et du seuil |
| Test | 2025 | 8 467 | 1 122 (13,3 %) | Mesure des décisions gelées |

: Partitions temporelles.

:::

::: {.tableau}

| Famille | Mesures et unités |
|:----------------|:------------------------------------------------------------|
| Météo du jour | Température min./moy./max. (°C), humidité min./moy. (%), vent moyen/max. (km/h), pluie (mm), déficit de pression de vapeur (kPa). |
| Historique météo | Pluie sur 7/30 jours (mm), jours depuis une pluie de 1 mm, moyennes sur 7 jours de température et d’humidité. |
| Indices de feu | FFMC, DMC, DC, ISI, BUI, FWI. Les agrégats journaliers et la réinitialisation annuelle limitent l’interprétation des seuils usuels. |
| Végétation et saison | NDVI, variation sur environ 32 jours, âge du composite (jours), jour dans l’année. |

: Les 24 prédicteurs et leurs unités.

:::

Le dictionnaire complet et les conditions de licence figurent dans *docs/dictionnaire_colonnes.md* et *docs/SOURCES.md*.

## Nettoyage, valeurs manquantes et valeurs extrêmes

**Cohérence.** L’audit vérifie les dates, la clé cellule/jour, les bornes physiques et les doublons. Il ne trouve aucun doublon exact ni aucune incohérence : pas d’humidité hors de 0–100 %, de température minimale supérieure à la maximale, ni de pluie ou de vent négatifs.

**Fuites de la cible.** *sample_kind*, *n_detections* et *max_frp* dérivent de la sélection ou de la cible. Par exemple, *max_frp* est vide sur 91 518 lignes (75,1 %), exactement celles qui n’ont pas de détection : sa seule présence donnerait la réponse. Ces trois colonnes sont retirées avant toute modélisation. La cible, la partition, les coordonnées, l’identifiant et l’année restent hors de la matrice explicative.

**Valeurs manquantes.** Parmi les 24 prédicteurs, seuls le NDVI, sa variation sur 32 jours et l’âge du composite ont des manques, sur les mêmes 63 lignes (0,05 %, dont 55 dans l’entraînement). Supprimer ces lignes changerait peu les effectifs, mais le modèle doit pouvoir classer une cellule dont l’image satellitaire manque. Nous imputons donc la médiane, moins sensible que la moyenne aux distributions asymétriques. Elle est apprise dans les lignes d’ajustement de chaque pli, jamais sur les lignes de contrôle.

**Valeurs extrêmes.** La règle de Tukey signale les valeurs hors de [Q1 − 1,5·IQR ; Q3 + 1,5·IQR], avec IQR = Q3 − Q1. Le tableau donne les huit variables les plus touchées de l’entraînement.

{{QUALITE|Valeurs extrêmes des prédicteurs selon la règle de Tukey, entraînement 2012–2023.}}

Les valeurs signalées concernent surtout la pluie. Trois journées sur quatre reçoivent au plus 0,1 mm : dès 0,3 mm, une averse ordinaire sort des moustaches. Ces mesures sont physiquement possibles (orages, longues sécheresses) et passent tous les contrôles de cohérence. Les supprimer retirerait des situations réelles, parfois les plus informatives. Nous les conservons et traitons leur influence par transformation : la recherche d’hyperparamètres compare Z-score, Min-Max, échelle robuste (médiane et IQR) et Yeo–Johnson [\[13\]](#ref-13), qui réduit l’asymétrie. L’arbre et la forêt n’utilisent que l’ordre des valeurs et y sont insensibles.

**Historique des feux et normale NDVI.** Le code source du producteur impose un délai pour l’historique des feux, un composite NDVI déjà clos et une normale 2000–2011. Les dates de construction et les événements FIRMS complets sont absents du CSV. La comparaison sur 3 348 lignes communes à l’échantillon public soutient l’identification de la version, mais une reconstruction à partir du seul train laisse 7 481 écarts sur 98 822 antécédents visibles. Faute de pouvoir vérifier ces colonnes, nous excluons *days_since_last_fire*, *ndvi_normal* et *ndvi_anomaly*.

## Exploration de l’entraînement

![Effectifs et part observée par année d’entraînement. Les variations concernent les cellules-jours échantillonnées.](results/siad03_extensions/exploration/annual.png){width=82%}

Les classes sont déséquilibrées : 27,2 % de détections dans l’entraînement et 7,6 % en 2024. Un modèle qui prédit toujours l’absence serait donc juste 92 fois sur 100 en 2024 sans retrouver une seule détection, ce qui écarte l’exactitude comme critère de choix. Les 24 prédicteurs sont numériques. Deux variables qualitatives, le mois et la classe de danger FWI, en sont dérivées puis encodées ; leur effet est mesuré à la section « Encodage explicite des variables qualitatives ». L’application permet de contrôler les valeurs manquantes, les distributions, les fréquences et les corrélations après chaque filtre.

## Associations de température et d’humidité

Pour chacune des deux variables, on compare les moyennes des classes dans chaque couple cellule/année où les deux classes existent. On calcule ensuite les écarts moyens annuels. Cette agrégation réduit la pseudo-réplication des cellules-jours. Le test binomial exact des signes porte sur les années aux écarts non nuls. Chaque année contribue un signe, quel que soit son nombre de cellules. Sous H0, un écart positif a une probabilité de 0,5 parmi les années sans égalité. H1 est bilatérale. Le choix du test évite une hypothèse de normalité sur douze amplitudes annuelles.

{{APPARIEMENTS|Écart moyen entre jours avec et sans détection, selon l’appariement.}}

Dans les deux analyses, les douze années vont dans le sens d’une température plus élevée et d’une humidité plus basse les jours positifs. Pour chaque variable, p brute = 0,00048828. La méthode de Holm [\[14\]](#ref-14) corrige les deux tests de chaque famille, avec p ajustée = 0,00097656. La sensibilité mensuelle réduit l’amplitude des différences. Elle réutilise les mêmes observations. L’indépendance des saisons demeure incertaine et les associations ne permettent aucune conclusion causale.

![Écarts annuels entre les jours avec et sans détection, après appariement par cellule et année. Source : entraînement 2012–2023.](figures/ecarts_annuels.png){width=74%}

## Distributions et corrélations sur le train

![Distribution des variables observées selon la classe sur le train. La superposition des distributions limite la séparation par une mesure isolée.](figures/distributions_train.png){width=84%}

![Corrélations entre variables numériques du train. Des mesures météo liées peuvent transmettre une information similaire au modèle.](figures/correlations_train.png){width=68%}

## Tests statistiques : choix et résultats

Ces tests portent uniquement sur le train 2012–2023 (*src/statistical_tests.py*, résultats dans *results/statistical_tests/data/*). Le type des données et les conditions d’application déterminent chaque choix :

::: {.texte .tableau}

| Question posée | Données comparées | Test retenu | Pourquoi ce test |
|:-----------------------------|:---------------------|:---------------------|:-------------------------------|
| Une mesure suit-elle une loi normale ? | 500 valeurs par classe | Shapiro–Wilk [\[15\]](#ref-15) | Condition du test t et de l’ANOVA, à vérifier d’abord |
| Diffère-t-elle entre les deux classes ? | 2 groupes indépendants | Mann–Whitney U [\[16\]](#ref-16) | Normalité rejetée : le test t est écarté |
| Diffère-t-elle entre les cinq mois ? | 5 groupes indépendants | Kruskal–Wallis [\[17\]](#ref-17) | Normalité rejetée : l’ANOVA est écartée |
| Le mois et la classe de FWI sont-ils liés à la détection ? | 2 variables qualitatives | Khi-deux [\[18\]](#ref-18) et V de Cramér | Effectifs attendus tous supérieurs à 5 |
| Deux mesures varient-elles ensemble ? | 2 variables numériques | Corrélation de Spearman [\[19\]](#ref-19) | Relations monotones et valeurs extrêmes ; Pearson suppose la linéarité |
| L’écart se répète-t-il chaque année ? | 12 écarts annuels appariés | Test des signes (section 2.4) | Une année compte une fois, quel que soit son nombre de cellules |
| Les six modèles diffèrent-ils ? | 6 modèles sur 5 plis communs | Friedman [\[20\]](#ref-20) (section 4.2) | Mesures appariées, cinq valeurs seulement |
| Deux règles se trompent-elles autant ? | Mêmes cellules-jours de 2024 | McNemar exact [\[21\]](#ref-21) (section 4.4) | Décisions binaires appariées |

: Choix des tests statistiques.

:::

Le seuil est α = 0,05 et chaque famille de tests est corrigée par Benjamini–Hochberg [\[22\]](#ref-22), qui contrôle la part de fausses découvertes (Holm pour les deux tests des signes). Avec plus de 100 000 lignes, presque tout écart devient « significatif » : la taille d’effet est la grandeur interprétée.

**Normalité (Shapiro–Wilk).** La statistique W = (Σ<sub>i</sub> a<sub>i</sub>x<sub>(i)</sub>)² / Σ<sub>i</sub> (x<sub>i</sub> − x̄)² compare la dispersion attendue sous une loi normale à la dispersion observée. H0 : l’échantillon vient d’une loi normale (W proche de 1). Sur des échantillons de 500 observations par classe, 40 des 48 combinaisons variable × classe rejettent H0 après correction ; pluie, DMC, ISI et BUI sont très asymétriques. Ce résultat justifie des tests de rang et, pour Naïve Bayes gaussien, la transformation de Yeo–Johnson testée dans la recherche d’hyperparamètres.

**Mann–Whitney U.** On ordonne ensemble les deux groupes, avec et sans détection. U = R₁ − n₁(n₁ + 1)/2, où R₁ est la somme des rangs des n₁ cellules-jours avec détection. H0 : une observation tirée de chaque groupe a autant de chances d’être la plus grande. La corrélation bisériale de rang r = 2U/(n₁n₀) − 1 mesure l’effet (|r| < 0,11 négligeable, < 0,28 faible, < 0,43 moyen).

{{MANN_WHITNEY|Test de Mann–Whitney par prédicteur : médianes et taille d’effet.}}

Les effets les plus nets concernent le déficit de pression de vapeur, FFMC, FWI, l’humidité et la température (|r| ≈ 0,32 à 0,36) ; le vent et le NDVI ont des effets négligeables malgré des p-values minuscules. Ces résultats rejoignent l’analyse appariée par cellule et année.

**Khi-deux d’indépendance.** H0 : le mois, ou le quartile de FWI, est indépendant de la classe. χ² = Σ (O − E)²/E compare les effectifs observés O aux effectifs attendus E = (total de la ligne × total de la colonne)/n. Tous les effectifs attendus dépassent 5 (condition d’application). Le V de Cramér, V = √(χ²/(n·min(l − 1, c − 1))) pour l lignes et c colonnes, mesure l’intensité entre 0 et 1.

{{KHI2|Khi-deux d’indépendance entre la classe et le mois ou le quartile de FWI.}}

La part de détections passe de 11,5 % en juin à 46,0 % en août, et de 9,5 % dans le premier quartile de FWI à 40,9 % dans le dernier. Ces taux décrivent l’échantillon apparié du producteur, pas un risque absolu.

**Kruskal–Wallis sur les mois.** Ce test généralise Mann–Whitney à k > 2 groupes indépendants. Nous comparons la distribution de chaque prédicteur entre les cinq mois de la saison (juin à octobre). H0 : les distributions sont identiques dans les cinq mois. La statistique H = 12/(n(n + 1))·Σ<sub>j</sub> R<sub>j</sub>²/n<sub>j</sub> − 3(n + 1), où R<sub>j</sub> est la somme des rangs du mois j, suit approximativement un khi-deux à k − 1 degrés de liberté. La taille d’effet ε² = H/(n − 1) est dite négligeable sous 0,01, faible sous 0,06, moyenne sous 0,14 et forte au-delà. Le jour de l’année, mécaniquement lié au mois, est le plus fort (ε² = 0,959) et n’est pas interprété.

{{KRUSKAL|Test de Kruskal–Wallis entre les cinq mois : dix effets les plus forts, hors jour de l’année.}}

Les écarts mensuels sont forts pour DC (ε² = 0,520), la variation du NDVI sur 32 jours (0,498), la température maximale sur 7 jours (0,458), DMC (0,443) et la température moyenne (0,433) ; le vent moyen (non affiché) reste négligeable (0,008). Les lignes d’une même période se ressemblent donc : mieux vaut valider sur des années entières que sur des lignes mélangées.

**Corrélations de Spearman.** Le coefficient ρ est la corrélation de Pearson calculée sur les rangs : il capte les relations monotones non linéaires et résiste aux extrêmes. Dix paires dépassent |ρ| = 0,9 :

{{SPEARMAN|Paires de prédicteurs dont la corrélation de rang dépasse 0,9 en valeur absolue.}}

Cette redondance (DMC/BUI, ISI/FWI, températures entre elles) contredit l’indépendance conditionnelle de Naïve Bayes et contribue sans doute à ses probabilités trop extrêmes (score de Brier de 0,387 sur 2024, le plus mauvais des six modèles). Elle n’empêche pas les arbres ni le SVM d’exploiter les variables.

**Limite commune.** Des cellules voisines observées le même jour partagent la même météo : les observations ne sont pas indépendantes et les p-values sont optimistes. L’analyse appariée précédente, qui agrège par année, répond en partie à cette limite.

# Fondements théoriques

## Vue d’ensemble

Ce chapitre rappelle, pour chaque algorithme du cours, la règle de décision et le rôle des hyperparamètres explorés au chapitre suivant. Tous sont utilisés dans leur version scikit-learn [\[23\]](#ref-23), sauf XGBoost. Le tableau résume pourquoi chacun demande une préparation différente.

::: {.texte .tableau}

| Algorithme | Idée et hypothèse principale | Sensible à l’échelle | Préparation apprise dans chaque pli |
|:----------------|:------------------------------|:----------:|:----------------------------------|
| Zero-R | Classe majoritaire : référence à dépasser | Non | Aucune |
| K-NN | Deux observations proches ont la même classe | Oui | Médiane, puis Z-score, Min-Max ou échelle robuste |
| Arbre de décision | Coupures successives, une variable à la fois | Non | Médiane |
| Random Forest | Moyenne d’arbres peu corrélés | Non | Médiane |
| Naïve Bayes | Variables indépendantes dans chaque classe | Non | Médiane, puis Yeo–Johnson ou 5 à 20 classes de quantiles |
| SVM | Marge maximale dans l’espace du noyau | Oui | Médiane, puis Z-score ou Yeo–Johnson |
| XGBoost, AdaBoost | Arbres courts ajoutés l’un après l’autre | Non | Médiane et Z-score (`ColumnTransformer`) |

: Algorithmes comparés et préparation des données.

:::

## Les six classifieurs du cours

**Zero-R.** La règle prédit la classe majoritaire du train, ŷ = argmax<sub>c</sub> P(c). Ses probabilités valent les fréquences a priori : sa ROC-AUC vaut 0,5 et son Average Precision la prévalence. Tout modèle utile doit le dépasser sur les métriques de la classe 1, pas sur l’accuracy.

**K plus proches voisins** [\[24\]](#ref-24)**.** Une observation reçoit la classe majoritaire (ou pondérée par 1/d) de ses K voisins selon la distance de Minkowski d<sub>p</sub>(x, z) = (Σ<sub>j</sub> |x<sub>j</sub> − z<sub>j</sub>|<sup>p</sup>)<sup>1/p</sup>, Manhattan pour p = 1, euclidienne pour p = 2. La distance additionne des écarts d’unités différentes : sans mise à l’échelle, DMC (centaines) masquerait l’humidité (dizaines). Nous comparons donc Z-score (x − μ)/σ, Min-Max (x − min)/(max − min) et une échelle robuste (x − médiane)/IQR. Un petit K a une variance élevée (frontière irrégulière) ; un grand K lisse la décision et augmente le biais.

**Arbre de décision** [\[25\]](#ref-25), [\[26\]](#ref-26)**.** Chaque nœud choisit la coupure qui maximise la réduction d’impureté. Avec p<sub>k</sub> la part de la classe k dans un nœud, l’entropie vaut H = −Σ<sub>k</sub> p<sub>k</sub> log₂ p<sub>k</sub> et l’indice de Gini G = 1 − Σ<sub>k</sub> p<sub>k</sub>². Le gain d’information d’une coupure est H(parent) − Σ<sub>v</sub> (n<sub>v</sub>/n)·H(v). Un arbre non contraint isole chaque observation (surapprentissage). Le pré-élagage limite la profondeur et l’effectif minimal par feuille ; le post-élagage coût-complexité retient le sous-arbre minimisant R(T) + α·|T|, où |T| est le nombre de feuilles.

**Random Forest** [\[27\]](#ref-27)**.** La forêt moyenne les probabilités de B arbres appris sur des échantillons bootstrap ; à chaque nœud, seule une fraction des variables est candidate (`max_features`). Ces deux sources d’aléa décorrèlent les arbres et réduisent la variance de la moyenne. L’importance d’une variable est la diminution totale d’impureté qu’elle apporte, moyennée sur les arbres.

**Naïve Bayes** [\[28\]](#ref-28)**.** La règle de Bayes donne P(c | x) ∝ P(c)·Π<sub>j</sub> P(x<sub>j</sub> | c) sous l’hypothèse d’indépendance conditionnelle des variables. GaussianNB modélise P(x<sub>j</sub> | c) par une loi normale ; `var_smoothing` ajoute une fraction de la plus grande variance pour stabiliser le calcul. CategoricalNB, appliqué aux variables discrétisées par quantiles, estime P(x<sub>j</sub> = v | c) = (N<sub>c,v</sub> + α)/(N<sub>c</sub> + α·m<sub>j</sub>) : α = 1 correspond au lissage de Laplace, qui évite une probabilité nulle pour une catégorie absente d’une classe. Les fortes corrélations de Spearman entre variables météo (section « Tests statistiques ») violent l’hypothèse d’indépendance : le classement reste exploitable mais les probabilités sont souvent trop extrêmes.

**Machines à vecteurs de support** [\[29\]](#ref-29)**.** Le SVM cherche l’hyperplan de marge maximale : min ½‖w‖² + C·Σ<sub>i</sub> ξ<sub>i</sub> sous y<sub>i</sub>(wᵀφ(x<sub>i</sub>) + b) ≥ 1 − ξ<sub>i</sub>. C arbitre entre largeur de marge et erreurs d’apprentissage. Le noyau k(x, z) = φ(x)ᵀφ(z) rend la frontière non linéaire : linéaire xᵀz, RBF exp(−γ‖x − z‖²), polynomial (γ·xᵀz + r)<sup>d</sup>. Un γ élevé restreint l’influence de chaque vecteur de support et rend la frontière plus irrégulière. Les scores de marge sont convertis en probabilités par la calibration de Platt [\[30\]](#ref-30), apprise par validation croisée interne au train.

## Boosting

**XGBoost** [\[31\]](#ref-31)**.** Le boosting de gradient construit une somme additive de petits arbres F<sub>M</sub>(x) = Σ<sub>m=1</sub><sup>M</sup> η·f<sub>m</sub>(x), où chaque nouvel arbre minimise une approximation du second ordre de la perte logistique, calculée à partir des prédictions des arbres précédents. Le taux d’apprentissage η contrôle la contribution de chaque arbre, la profondeur limite les interactions et le nombre d’arbres règle la capacité. La régularisation L1/L2, le sous-échantillonnage des lignes et des colonnes et la pénalité des feuilles réduisent le surapprentissage. La probabilité prédite est σ(F<sub>M</sub>(x)). XGBoost est retenu ici comme représentant du boosting de gradient, avec une grille volontairement réduite.

**AdaBoost** [\[32\]](#ref-32)**.** AdaBoost combine des classifieurs faibles h<sub>m</sub> en repondérant les observations mal classées : w<sub>i</sub> ← w<sub>i</sub>·exp(α<sub>m</sub>·1[y<sub>i</sub> ≠ h<sub>m</sub>(x<sub>i</sub>)]), avec α<sub>m</sub> = η·ln((1 − ε<sub>m</sub>)/ε<sub>m</sub>), η le taux d’apprentissage et ε<sub>m</sub> l’erreur pondérée du classifieur. Avec des classes notées ±1, la décision finale est le signe de Σ<sub>m</sub> α<sub>m</sub>h<sub>m</sub>(x). Avec des arbres courts et une perte exponentielle, AdaBoost est sensible aux observations atypiques ; le taux d’apprentissage et le nombre d’arbres règlent le compromis biais-variance.

## Pipeline hermétique et `ColumnTransformer`

Les 24 entrées sont numériques, mais elles n’ont ni la même unité ni la même échelle. Dans le lot de boosting, chaque pipeline est un `Pipeline` dont la première étape est un `ColumnTransformer([('mesures', Pipeline([...]), features)])` : imputation médiane puis standardisation, ajustées à l’intérieur de chaque pli d’entraînement. La validation 2024 ne participe donc ni au calcul des médianes ni à celui des moyennes et écarts-types. Ce choix répond directement à la remarque du 23 novembre 2026 sur l’absence de `ColumnTransformer` explicite et sur le risque de fuite de données.

## Métriques d’évaluation

Avec VP, FP, FN, VN : précision P = VP/(VP + FP), rappel R = VP/(VP + FN), F1 = 2PR/(P + R). Le F1 macro moyenne le F1 des deux classes ; le F1 pondéré les pondère par leurs effectifs. La ROC-AUC est la probabilité qu’un positif reçoive un score supérieur à un négatif ; elle ne dépend pas de la prévalence. L’Average Precision (aire sous la courbe précision-rappel) dépend de la prévalence et se compare donc à celle-ci (0,076 en 2024) ; elle est plus informative que la ROC-AUC quand les positifs sont rares [\[33\]](#ref-33).

# Optimisation K-Fold et évaluation sur 2024

## Optimisation K-Fold (K = 5) des six classifieurs

Une première étude (annexe A) comparait des grilles réduites en validation chronologique. L’étude principale (*src/optimisation.py*, *results/optimisation_kfold/*) répond à l’exigence d’une recherche systématique avec K ≥ 5 : elle reprend les six modèles, avec des espaces plus larges et un critère indépendant du seuil. Dans tous les tableaux, l’écart type entre plis est calculé avec n − 1.

**Plis.** `StratifiedGroupKFold` à cinq plis sur les 104 979 lignes du train, avec l’année comme groupe : chaque année est contrôlée une fois, jamais partagée entre apprentissage et contrôle (deux cellules voisines du même jour ont la même météo), et la proportion de détections reste voisine d’un pli à l’autre (23,6 % à 29,6 %). 2024 et 2025 ne sont jamais lus pendant la recherche.

**Prétraitement dans le pipeline.** Imputation médiane, mise à l’échelle (Z-score, Min-Max, robuste ou Yeo-Johnson selon le modèle) et discrétisation sont des étapes du `Pipeline` : elles sont réapprises sur la partie apprentissage de chaque pli. Le choix de la transformation fait partie de la recherche.

**Critère.** L’Average Precision moyenne des cinq plis. La prévalence varie de 13 % à 43 % selon les années du train ; un F1 au seuil 0,50 dépendrait surtout de cette prévalence, alors que l’AP évalue le classement sans seuil. Le seuil est fixé ensuite sur 2024.

{{KF_RECHERCHE|Recherche d’hyperparamètres par modèle.}}

Espaces explorés. **K-NN** : K ∈ {5, 15, 31, 51, 101, 201}, Manhattan ou euclidienne, vote uniforme ou pondéré, trois normalisations. **Arbre** : Gini ou entropie, profondeur 4 à illimitée, feuilles de 10 à 200 observations, ccp_alpha ∈ {0 ; 10⁻⁴ ; 10⁻³}, pondération des classes. **Forêt** : 20 tirages parmi 576 combinaisons (100 ou 200 arbres, profondeur, feuilles, fraction de variables, critère, pondération bootstrap). **Naïve Bayes** : GaussianNB (lissage de variance 10⁻¹¹ à 10⁻³, avec ou sans Yeo-Johnson) et CategoricalNB sur 5, 10 ou 20 classes de quantiles avec α ∈ {0,1 ; 1 ; 10}. **SVM** : noyau linéaire (C de 0,01 à 10), RBF (C de 0,1 à 100, γ ∈ {0,01 ; 0,1 ; scale}) et polynomial de degré 2 ou 3, chacun avec Z-score ou Yeo-Johnson ; 10 000 lignes stratifiées par pli à cause du coût quadratique.

**Réglages retenus.** Arbre : Gini, profondeur 16, 200 observations minimum par feuille, ccp_alpha = 10⁻⁴, classes équilibrées. Forêt : 200 arbres, entropie, profondeur 16, 20 par feuille, 50 % des variables par nœud, pondération par échantillon bootstrap. K-NN : K = 201, euclidienne, vote pondéré, Min-Max (voir le paragraphe suivant sur l’extension de la grille). Naïve Bayes : CategoricalNB, 20 classes, α = 0,1. SVM : polynomial de degré 2, C = 1, Yeo-Johnson.

**Extension de la grille K-NN.** K = 201 étant la borne supérieure de la grille, nous avons relancé la même recherche (mêmes plis, même AP, mêmes distances, votes et normalisations) pour K = 301 et 401 (`src/knn_grille_etendue.py`, `results/knn_grille_etendue/`). Meilleure AP K-Fold par valeur de K : 0,5234 (101), 0,5273 (201), **0,5279 (301)**, 0,5278 (401). L’optimum est désormais intérieur à la grille : la courbe monte jusqu’à K ≈ 200 puis forme un plateau. L’écart entre K = 201 et K = 301 (0,0006) est plus de cent fois plus petit que l’écart type entre plis (0,08) ; les deux réglages sont donc équivalents. Le pipeline publié (K = 201) est conservé : le remplacer modifierait le lot gelé dont les scores 2025 sont déjà publiés, sans gain mesurable.

**Pourquoi 10 000 lignes pour le SVM.** Un SVM à noyau résout un problème quadratique dont le coût croît entre n² et n³ avec le nombre n de lignes. Avec le réglage retenu, sur les mêmes cinq plis, nous avons mesuré l’effet du plafond (`src/svm_taille_apprentissage.py`, `results/svm_taille_apprentissage/`) :

::: {.tableau}

| Lignes par ajustement | AP K-Fold (± écart type) | ROC-AUC K-Fold | Temps moyen d’un ajustement |
|---|---:|---:|---:|
| 10 000 | 0,520 ± 0,078 | 0,749 | 3 s |
| 20 000 | 0,525 ± 0,070 | 0,752 | 16 s |
| 40 000 | 0,531 ± 0,071 | 0,755 | 50 s |
| toutes (78 268 à 87 706) | 0,536 ± 0,074 | 0,757 | 239 s |

: SVM retenu : effet du nombre de lignes d’ajustement.

:::

Passer de 10 000 lignes à toutes les lignes multiplie le temps d’un ajustement par 70 environ pour un gain d’AP de 0,016, près de cinq fois plus petit que l’écart type entre plis. La grille de 44 candidats × 5 plis aurait demandé plusieurs heures sans plafond, et certains noyaux RBF à C = 100 convergent bien plus lentement. Le sous-échantillon stratifié (jamais appliqué aux lignes de contrôle) garde donc la recherche faisable sans fausser la comparaison. Le gain, modeste mais régulier, indique qu’un SVM final ajusté sur tout le train serait un peu meilleur ; le modèle gelé n’est pas réajusté, car son résultat 2025 est déjà publié.

## Avant et après optimisation

Chaque modèle est aussi évalué avec les paramètres par défaut de scikit-learn, sur les mêmes plis et avec le même prétraitement minimal.

{{KF_AVANT_APRES|Average Precision avant et après optimisation.}}

![Average Precision avant et après optimisation, en validation croisée (barres d’erreur : écart-type sur 5 plis) et sur 2024.](figures/optimisation/avant_apres.png){width=92%}

L’optimisation est surtout utile là où le défaut surapprend : l’arbre non contraint atteint une AP d’apprentissage de 1,00 pour 0,31 en contrôle ; élagué, il passe à 0,58 et 0,50. K-NN gagne 0,13 en passant de K = 5 à K = 201. La forêt, le SVM et Naïve Bayes gagnent 0,02 à 0,03. Sur 2024 le gain se transfère pour l’arbre, K-NN et le SVM, mais l’AP de Naïve Bayes recule de 0,120 à 0,107 : un réglage choisi sur des années à 27 % de positifs ne garantit pas le meilleur classement d’une saison à 7,6 %. Nous ne corrigeons pas ce recul après coup, car ce serait sélectionner sur la validation.

**Les écarts entre modèles sont-ils significatifs ?** Les six modèles optimisés sont mesurés sur les mêmes cinq plis ; cinq valeurs ne permettent pas de vérifier une normalité. Le test de Friedman compare donc leurs rangs par pli.

{{FRIEDMAN|Average Precision par pli des six modèles optimisés.}}

χ² de Friedman = 23,2 (5 ddl), p = 0,0003 : au moins un modèle se distingue. Rangs moyens : forêt 1,4, K-NN 2,0, SVM 2,6, arbre 4,0, Naïve Bayes 5,0, Zero-R 6,0. Avec cinq plis, les écarts d’AP moyenne entre forêt, K-NN et SVM (0,007 à 0,020) restent très inférieurs à leur variabilité entre plis (0,08).

## Évaluation multicritère sur 2024

Chaque modèle est évalué au seuil qui maximise son F1 sur 2024 (grille de pas 0,05). Le tableau rassemble les métriques demandées : accuracy, précision, rappel, F1 de la classe 1, F1 macro et pondéré, ROC-AUC et Average Precision.

{{KF_2024|Métriques 2024 des six modèles optimisés, au seuil de F1 maximal.}}

{{KF_ERREURS|Décisions 2024 des six modèles aux mêmes seuils.}}

![Courbes ROC et précision-rappel 2024 des six modèles optimisés. Pointillés : diagonale et prévalence (0,076), qui est aussi la courbe précision-rappel de Zero-R.](figures/optimisation/roc_pr_2024.png){width=94%}

L’accuracy est trompeuse : Zero-R obtient 0,924 au seuil 0,50 en ne détectant aucun feu. Le F1 pondéré est dominé par la classe 0 (92 % des lignes) ; le F1 macro et l’AP rendent mieux compte de la classe rare. Hors Zero-R, les modèles ont des ROC-AUC voisines (0,61 à 0,62) et des AP de 0,10 à 0,11 pour une prévalence de 0,076 : la discrimination est réelle mais faible.

**Règle de sélection.** Le modèle à l’AP 2024 la plus élevée des six est retenu, puis son seuil de F1 maximal. Le SVM polynomial (AP 0,112) au seuil 0,20 est enregistré dans *results/optimisation_kfold/decision.json* au commit cf9d095, avec les empreintes SHA-256 du pipeline, du protocole et du dataset, avant toute mesure de cette décision sur 2025.

**Ces écarts dépassent-ils le hasard d’une saison ?** Une AP mesurée sur 2024 dépend des journées observées. Nous tirons 2 000 fois avec remise les 153 journées entières [\[34\]](#ref-34) : les cellules d’un même jour, qui partagent leur météo, restent ensemble. Pour chaque tirage, les modèles sont mesurés sur les mêmes journées, ce qui donne un écart apparié avec le SVM (`src/analyse_2024_kfold.py`).

{{INCERTITUDE|Incertitude des scores 2024 : intervalles à 95 % sur 2 000 tirages de journées entières.}}

Le SVM dépasse nettement Zero-R. En revanche, son avance sur la forêt, K-NN et Naïve Bayes a un intervalle qui contient zéro. L’écart avec l’arbre l’exclut de justesse, et le contient si l’on tire des semaines entières au lieu de journées ([−0,022 ; 0,002]). La saison 2024 ne prouve donc pas que le SVM est le meilleur modèle : la règle fixée à l’avance en désigne un parmi des modèles voisins, sans choix après coup.

![Matrices de confusion 2024 aux seuils fixés sur 2024.](figures/optimisation/confusions_2024.png){width=80%}

## Erreurs du modèle retenu sur 2024

Toute cette section décrit le SVM polynomial retenu. Au seuil 0,20, il retrouve 446 des 643 détections et émet 3 925 fausses alertes.

**Effet du seuil.** Les trois seuils viennent du protocole.

{{ALERTES|SVM retenu : effet du seuil sur 2024.}}

Descendre de 0,35 à 0,20 retrouve 220 détections de plus pour 2 059 fausses alertes supplémentaires, soit environ neuf par détection gagnée. Pour un service de surveillance, manquer un feu coûte plus qu’une alerte inutile : un seuil bas privilégie donc le rappel. Le rapport exact entre ces deux coûts reste à fixer avec les gestionnaires.

**Profil des erreurs.** Les fausses alertes ressemblent aux vraies détections (médianes : 33,7 °C, 48 % d’humidité et FWI 58, contre 34,3 °C, 44 % et 64) : ce sont des journées propices au feu sans détection. Les détections manquées surviennent par temps plus frais et plus humide (29,1 °C, 64 %, FWI 37), ce qui peut correspondre à des brûlages ou à des départs d’origine humaine que la météo n’annonce pas. Les quartiles de température, définis sur l’entraînement, montrent le même effet :

{{TEMPERATURE|SVM retenu : décisions 2024 par quartile de température de l’entraînement.}}

Le modèle retrouve 224 des 248 détections du quartile le plus chaud, avec 1 785 fausses alertes, mais seulement 22 sur 73 dans le plus frais. Par mois, le rappel vaut 0,518 en juin, 0,934 en juillet, 0,924 en août, 0,562 en septembre et 0,472 en octobre ; juillet et août concentrent 65 % des fausses alertes. Le SVM reconnaît donc surtout les journées d’été chaudes et sèches.

**Probabilités.** Le score de Brier vaut 0,118 sur 2024 : c’est le meilleur des cinq modèles entraînés, mais il reste moins bon que celui de Zero-R (0,109). Parmi les 756 cellules-jours dont la probabilité est comprise entre 0,4 et 0,5 (moyenne 44,8 %), 10,6 % seulement portent une détection. Le modèle a appris sur des années à 27 % de détections et surestime une saison à 7,6 %. Ses probabilités classent les journées ; elles ne se lisent pas comme un risque absolu.

**Comparaison des décisions.** Le test de McNemar compare la règle SVM (modèle et seuil) à chacune des autres sur les mêmes cellules-jours :

{{MCNEMAR|Désaccords entre la règle SVM et chaque autre règle sur 2024.}}

Toutes les différences sont significatives après correction BH (p < 10⁻²⁷), dans des sens différents : le SVM se trompe moins souvent que l’arbre et K-NN, mais plus souvent que GaussianNB et la forêt, dont les seuils produisent moins d’alertes. McNemar compare des taux d’erreurs globaux, qui récompensent ici les règles prudentes ; il ne remplace pas l’AP comme critère de sélection.

## Encodage explicite des variables qualitatives

Les 24 prédicteurs du protocole sont numériques. Deux variables qualitatives peuvent toutefois en être dérivées sans information nouvelle : le mois, calculé depuis `doy` (calendrier non bissextile, décalage possible d’un jour en année bissextile), et la classe de danger FWI, définie par les bornes européennes EFFIS (5,2 ; 11,2 ; 21,3 ; 38 ; 50). Le mois, nominal, est encodé en One-Hot (12 colonnes) ; la classe de danger, ordinale, est encodée de 0 (« Très faible ») à 5 (« Extrême ») puis ramenée dans [0, 1] pour K-NN et le SVM. Un `ColumnTransformer` applique à chaque groupe son prétraitement : les 24 mesures conservent l’imputation et la transformation du modèle optimisé, les deux nouvelles colonnes reçoivent une imputation par la modalité la plus fréquente puis leur encodeur. Toutes ces étapes sont apprises dans les lignes d’ajustement de chaque pli.

**À quoi sert chaque encodage.** Le mois est *nominal* : juin n’est pas « plus petit » qu’octobre. Le coder 6 ou 10 imposerait à K-NN et au SVM une distance artificielle entre mois, et à l’arbre des coupures du type « mois ≤ 7 » sans sens métier. Le One-Hot donne une colonne binaire par mois : deux jours du même mois sont à distance nulle sur ce groupe, deux mois différents sont tous à la même distance, et Naïve Bayes estime une probabilité de détection propre à chaque mois. La classe de danger FWI est au contraire *ordinale* : « Élevé » est bien plus dangereux que « Faible ». L’encodage ordinal (0 à 5) conserve cet ordre en une seule colonne, ce qu’un One-Hot perdrait, et permet à l’arbre de couper « danger ≥ Élevé ». Exemple sur trois cellules-jours, avec les fonctions de `src/encodage.py` :

::: {.tableau}

| `doy` | `fwi` | Mois | One-Hot du mois (12 colonnes) | Classe FWI | Code ordinal | Après Min-Max (K-NN, SVM) |
|-----:|-----:|:---------|:-----------------------------|:----------|-------:|--------------:|
| 160 | 8,0 | juin | 1 dans `mois_6`, 0 ailleurs | Faible | 1 | 0,2 |
| 213 | 27,0 | août | 1 dans `mois_8`, 0 ailleurs | Élevé | 3 | 0,6 |
| 275 | 55,0 | octobre | 1 dans `mois_10`, 0 ailleurs | Extrême | 5 | 1,0 |

: Encodage de trois cellules-jours.

:::

L’ablation compare, pour chaque modèle optimisé, les 24 entrées de référence et les 37 colonnes encodées, sur les cinq mêmes plis K-Fold puis sur 2024 (tableau ci-dessous, figure suivante). Les lignes de référence reproduisent exactement les AP de validation croisée publiées.

{{ENCODAGE|Ablation de l’encodage explicite, en K-Fold puis sur 2024.}}

![Ablation de l’encodage explicite : AP K-Fold moyenne et écart type par modèle.](results/encodage_kfold/ablation.png){width=58%}

Les écarts ne dépassent pas 0,01 d’AP et restent très inférieurs à la dispersion entre plis (0,07 à 0,10). Naïve Bayes est le seul modèle qui progresse dans les cinq plis (+0,010) : le mois lui apporte probablement une catégorie saisonnière que la discrétisation de `doy` en quantiles ne reproduit pas. Pour les arbres, la forêt, K-NN et le SVM, l’information était déjà accessible par `doy` et `fwi`. L’encodage explicite n’est donc pas retenu dans la décision, qui reste celle gelée au commit `cf9d095` ; ce choix ne s’appuie que sur le train et 2024.

## Changements entre entraînement et validation

![Climat et part positive de juin à octobre. Les bandes indiquent les quartiles des mesures par mois dans chaque cohorte.](results/post_freeze/development_profiles/comparaison_mensuelle.png){width=94%}

En août, la température maximale médiane est proche dans les deux cohortes (33,5 °C en entraînement et 33,7 °C en 2024). La part des détections passe pourtant de 46,0 % à 10,1 % dans les cellules-jours échantillonnées. Cette comparaison par mois montre pourquoi un changement de prévalence ne se réduit pas à une variation de température. Les blocs de coordonnées d’un degré, les effectifs mesurés et les quantiles se trouvent dans *results/post_freeze/development_profiles/*.

# Test final sur 2025

## Deux décisions successives, chacune gelée avant ouverture

La saison 2025 n’a jamais servi à choisir une variable, un modèle, un réglage ou un seuil. Elle a servi à mesurer deux décisions, enregistrées dans Git avant chaque ouverture : le SVM linéaire de la première étude (commit ece0598, 21 novembre 2026), puis le SVM polynomial de l’étude principale (commit cf9d095, 1<sup>er</sup> décembre 2026).

{{DECISIONS_2025|Les deux décisions gelées, mesurées sur 2025.}}

**Pourquoi la seconde remplace la première.** Le cahier des charges demande une recherche par GridSearchCV ou RandomizedSearchCV en K-Fold (K ≥ 5) pour chaque modèle réglable ; la première étude utilisait des grilles réduites et des plis chronologiques. Le remplacement ne vient pas d’un meilleur score sur 2024 : l’AP de la première décision y était plus élevée (0,120, et 0,122 pour le Naïve Bayes du même lot) que celle de la seconde (0,112). Ces écarts restent dans l’incertitude d’une saison : +0,008 [−0,008 ; 0,022] pour le premier SVM et +0,011 [−0,012 ; 0,031] pour le premier Naïve Bayes, avec le même tirage de journées qu’au chapitre 4.

**Limite.** La seconde étude a été conçue après la publication du premier résultat de 2025. Ses réglages, son modèle et son seuil viennent uniquement de 2012–2023 et de 2024, mais 2025 n’était plus une saison inconnue de l’équipe. La comparaison entre les deux lignes du tableau est donc descriptive.

## Résultat de la décision retenue

*src/final_evaluation_kfold.py* refuse d’ouvrir 2025 si la décision diffère de sa version enregistrée dans Git ou si une empreinte a changé. Les cinq autres modèles sont mesurés à leur seuil 2024 à titre descriptif ; aucun choix n’en découle.

{{KF_2025|Métriques 2025 des six modèles, aux seuils fixés sur 2024.}}

![Courbes ROC et précision-rappel 2025, modèles et seuils figés.](figures/optimisation/roc_pr_2025.png){width=94%}

![Matrices de confusion 2025 des six modèles, aux seuils fixés sur 2024. La décision retenue est celle du SVM.](figures/optimisation/confusions_2025.png){width=80%}

Le SVM polynomial retrouve 776 des 1 122 détections avec 3 708 fausses alertes : sur 100 alertes, environ 17 correspondent à une détection. Annoncer une détection partout donnerait un F1 de 0,234, contre 0,277 pour le modèle. Son AP (0,187 pour une prévalence de 0,133) est la plus élevée des six, ce qui suggère que le critère de sélection s’est transféré ; son F1 est au niveau de ceux de l’arbre (0,278) et de K-NN (0,279). Le F1 plus élevé qu’en 2024 vient surtout de la prévalence (13,3 % contre 7,6 %).

Par rapport à la première décision, la règle retenue émet 1 106 fausses alertes de moins pour 124 détections retrouvées de moins, et ses mesures sans seuil sont un peu plus hautes (ROC-AUC +0,022, AP +0,009). Ces écarts sont petits et mesurés sur une seule saison. Le résultat soutient une classification rétrospective exploratoire. Une alerte opérationnelle demanderait des mesures connues à l’avance, une évaluation prospective et une estimation du coût des erreurs.

# Benchmark complémentaire : XGBoost et AdaBoost

## Objectif et protocole hermétique

Le retour du 23 novembre 2026 demandait d’ajouter XGBoost et AdaBoost au benchmark, avec une matrice de confusion normalisée et une courbe précision-rappel. Ce lot est volontairement séparé du benchmark gelé : aucun fichier de `results/benchmark_final/`, `results/test_final/` ou `config/protocole.json` n’est réécrit, et 2025 n’est pas ouvert. Le code et les artefacts se trouvent dans `src/boosting_benchmark.py` et `results/boosting/benchmark/`.

Chaque famille est un `Pipeline` dont la première étape est un `ColumnTransformer` : imputation médiane puis standardisation des 24 mesures, ajustées dans chaque pli chronologique. Les cinq plis reprennent les années 2019 à 2023 ; chaque année est contrôlée entière et l’apprentissage ne contient que les années antérieures. Quatre réglages par famille sont comparés par F1 moyen sur les plis. Le seuil 0,50 est appliqué à la validation 2024, sans réglage sur cette saison.

{{BOOST_CV|Boosting : réglages retenus et scores de validation chronologique.}}

## Résultats sur 2024

{{BOOST_SCORES|Boosting : métriques 2024 au seuil 0,50.}}

{{BOOST_CONFUSIONS|Boosting : matrices de confusion 2024, en effectifs.}}

La matrice normalisée par ligne complète les effectifs bruts : elle donne la part des décisions prises pour chaque classe réelle.

{{BOOST_NORMALISEES|Boosting : matrices de confusion 2024 normalisées par ligne.}}

![Courbes ROC et précision-rappel 2024 des deux modèles de boosting. Pointillés : diagonale ROC et prévalence (0,076).](figures/boosting/roc_pr_2024.png){width=94%}

![Matrices de confusion normalisées par ligne, validation 2024 au seuil 0,50. Les effectifs sont entre parenthèses.](figures/boosting/confusions_normalisees_2024.png){width=94%}

Au seuil 0,50, XGBoost obtient un F1 de 0,122, une AP de 0,108 et une ROC-AUC de 0,619 ; AdaBoost un F1 de 0,128, une AP de 0,101 et une ROC-AUC de 0,615. Les deux modèles retrouvent environ 13 % des 643 détections, avec une spécificité supérieure à 91 %. Le score de Brier est meilleur pour XGBoost (0,118) que pour AdaBoost (0,178), ce qui signale une calibration moins bonne de ce dernier.

**Mêmes plis que les six modèles.** Pour rendre la comparaison directe, SIAD03 a repris les pipelines et les grilles d’IASD17 sans les modifier, avec le protocole commun : K-Fold groupé par année (K = 5) sur le train, sélection sur l’AP, puis validation 2024 au seuil de F1 maximal (`src/boosting_kfold.py`).

{{BOOST_KFOLD|Boosting évalué sur les plis communs aux six modèles.}}

XGBoost obtient la meilleure AP en validation croisée (0,544, au niveau de la forêt) mais une AP 2024 de 0,107, inférieure à celle du SVM (0,112) : la règle de décision fixée avant 2025 retient toujours le SVM.

## Lecture et limites

Les courbes précision-rappel restent proches de la prévalence (0,076) et l’AP ne dépasse pas 0,108 : le signal capté est réel mais faible, comme pour les six modèles du benchmark principal. XGBoost et AdaBoost ne battent pas le SVM retenu, dont l’AP 2024 vaut 0,112 et dont le seuil 0,20 retrouve 446 détections. Les F1 ne se comparent qu’à règle de seuil égale. À 0,50, le SVM ne retrouve lui aussi que 81 détections sur 643 (F1 0,11). Au seuil de F1 maximal sur 2024, fixé de la même façon pour tous, les trois modèles atteignent 0,178. L’avantage du SVM tient donc à la seule AP et reste faible : 0,005 face à XGBoost, un écart du même ordre que ceux que la saison 2024 ne départage pas (chapitre 4). La décision gelée reste le SVM au seuil 0,20, car la règle porte sur l’AP 2024.

Ce comparatif remplit néanmoins l’objectif méthodologique : il vérifie que deux familles de boosting, souvent performantes sur de grands jeux tabulaires, ne dominent pas ici un jeu de 24 variables corrélées, déséquilibré et soumis à un changement de prévalence entre 2012–2023 et 2024. Les pipelines sont sérialisés, les scores de validation sont reproduits à 10⁻⁶ près par les tests et les deux modèles sont disponibles dans Model Arena et Prediction Studio.

# Interprétation des modèles

## Contributions SHAP d’une observation

La page SHAP [\[35\]](#ref-35) explique le score de la classe avec détection. Le point de départ est le score moyen du modèle sur un fond de vingt observations complètes du train. Une contribution positive augmente le score par rapport à cette référence. Le graphique individuel en cascade relie la base au score obtenu pour la cellule-jour. La vue globale résume l’amplitude et le sens des contributions sur des observations complètes de validation 2024.

![Explications de scores dans la page SHAP de Wildfire Atlas.](docs/captures/shap-integration.png){width=86%}

Pour l’arbre et la forêt, TreeExplainer calcule les contributions en tenant compte de la structure des arbres et du fond choisi, en espace de probabilité. Pour les huit autres pipelines, deux permutations des variables et leurs parcours inverses approximent les contributions. La somme peut restituer le score avec précision alors que la répartition entre variables dépend des permutations.

Sur 25 observations de validation tirées avec la graine 42, l’écart absolu maximal entre le score positif et la base augmentée des contributions atteint 6,78 × 10⁻⁸ pour l’arbre, 1,80 × 10⁻⁸ pour la forêt, 5,96 × 10⁻⁸ pour XGBoost et au plus 3,33 × 10⁻¹⁶ pour les sept autres pipelines ; aucun écart ne dépasse 10⁻⁷. Les 25 observations ne contiennent qu’une détection, et le fond en contient quatre. Un classement global sur cet échantillon possède donc une portée limitée. Les températures corrélées partagent de l’information et le masquage peut combiner des valeurs peu plausibles. Ces contributions décrivent la réponse du modèle à la référence choisie.

## Importance des variables par permutation

L’importance par permutation, introduite avec la forêt aléatoire [\[27\]](#ref-27), mesure la baisse d’Average Precision sur la validation 2024 quand on mélange une seule variable, les autres restant intactes (cinq répétitions, graine 42). Contrairement à l’importance d’impureté, elle s’applique à tout modèle, y compris au SVM retenu. Le calcul est postérieur au gel et ne modifie aucune décision (`python -m src.interpretation --output results/interpretation`).

![Baisse moyenne de l’AP 2024 quand une variable est permutée (12 premières variables, barres d’erreur = écart-type sur 5 permutations).](figures/optimisation/importance_permutation.png){width=92%}

Pour le SVM, la température moyenne domine (baisse d’AP de 0,024 ± 0,001), suivie du vent moyen (0,013), de l’indice de sécheresse DC (0,012), du déficit de pression de vapeur maximal (0,012) et du jour de l’année (0,011). La forêt optimisée dépend surtout de l’humidité moyenne (0,005) et du jour de l’année (0,003). Plusieurs variables de la forêt ont une importance négative (vent maximal −0,008, température minimale −0,006) : les mélanger améliore légèrement l’AP de 2024. Ce signe traduit des relations apprises sur 2012–2023 qui ne se transfèrent pas à 2024, cohérent avec les changements de distribution entre l’entraînement et 2024 décrits au chapitre 4. Les variables très corrélées (températures, indices FWI) se partagent l’information : en permuter une seule sous-estime l’importance du groupe.

## Règles lisibles d’un arbre de profondeur 3

Un arbre de profondeur 3 (au moins 500 observations par feuille, classes équilibrées) est appris sur le train pour donner des règles qu’un forestier peut lire. La part de détections affichée est mesurée sur le train dans chaque feuille.

::: {.tableau}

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

: Feuilles d’un arbre de profondeur 3, entraînement 2012–2023.

:::

L’indice FWI forme la première coupure, puis la sécheresse de fond (DC) et la saison. La part de détections passe de 2,3 % dans la feuille la plus humide à 46,8 % lorsque le FWI et le DC sont élevés. Sur 2024, cet arbre atteint une AP de 0,093 et une ROC-AUC de 0,592, en dessous du SVM retenu (AP 0,112). Il sert à expliquer le signal, pas à décider.

# Application, contributions et reproduction

## Espaces de Wildfire Atlas

<figure class="captures"><img src="docs/captures/prediction-studio.png" alt="Prediction Studio" /><img src="docs/captures/model-arena-test-2025.png" alt="Model Arena, test final 2025" /><img src="docs/captures/key-findings.png" alt="Key Findings" /><img src="docs/captures/data-explorer.png" alt="Data Explorer" /><figcaption>Wildfire Atlas (décembre 2026). De gauche à droite et de haut en bas : Prediction Studio, Model Arena (vue « Test final 2025 »), Key Findings et Data Explorer (statistiques descriptives).</figcaption></figure>

L’application compte neuf espaces, tous alimentés par les fichiers publiés du dépôt :

- **Command Center** synthétise la couverture des données et des modèles.
- **Data Explorer** applique les mêmes filtres aux statistiques descriptives (médiane, IQR, asymétrie, aplatissement, coefficient de variation), aux données manquantes, aux histogrammes et KDE, aux fréquences, à la part de détections par mois, année et classe de danger FWI, aux corrélations et à l’export.
- **Geo Intelligence** affiche les cellules sur une carte et contrôle leurs coordonnées.
- **Scientific Insights** présente le protocole, les tests appariés et les cinq familles de tests statistiques.
- **Model Arena** compare les modèles avant et après optimisation : tableau multicritère, courbes ROC et précision-rappel, matrice de confusion à seuil réglable, Friedman et McNemar, alertes de 2024 par mois et par seuil. Une vue distincte présente le test 2025 de la décision retenue ; la première décision n’y figure qu’en historique.
- **Prediction Studio** recalcule la classe et la probabilité à chaque modification. Trois scénarios tirés d’observations réelles initialisent le formulaire et les huit variables les plus influentes se règlent par curseur. Deux panneaux comparent les six modèles sur la même saisie et tracent la probabilité en fonction d’une variable. Le studio accepte aussi un CSV de 24 mesures par ligne.
- **Explainability** affiche les contributions SHAP globales et individuelles.
- **Key Findings** résume cinq constats lus dans les résultats publiés ; **Team** affiche les rôles et la matrice des contributions.

L’application couvre les quatre volets analytiques demandés : contrôle qualité (types, doublons, valeurs manquantes), EDA interactif (distributions, fréquences, corrélations, KDE), validation statistique formelle (Shapiro–Wilk, Mann–Whitney, khi-deux, Kruskal–Wallis, Spearman) et benchmark avec inférence par lot (Model Arena, Prediction Studio, import CSV et export des scores). Les dix pipelines sont exposés dans Model Arena ; XGBoost et AdaBoost y affichent leur courbe précision-rappel et leur matrice de confusion normalisée.

## Contributions

- **IASD12** a créé le dépôt et le cadrage initial, puis apporté le lot K-NN et ACP, corrigé ensuite par SIAD03 d’après son travail (annexe A.3).
- **IASD17** a apporté l’arbre de décision historique, l’explicabilité SHAP, les tranches de score, la prédiction par lot et le benchmark XGBoost/AdaBoost (chapitre 6).
- **SIAD03** a réalisé l’audit, le nettoyage, l’EDA, les tests statistiques, Zero-R et Naïve Bayes, l’optimisation K-Fold des six modèles, le gel et le test 2025, l’application, l’intégration et ce rapport, avec assistance de développement.

Les contributions se vérifient dans l’historique Git ; le README et l’espace *Team* en donnent la matrice.

## Déploiement et reproduction

L’application est déployée sur Streamlit Community Cloud (https://wildfire-atlas-algerie.streamlit.app) ; après une période sans visite, elle se met en veille et le bouton « Yes, get this app back up! » la relance en une minute environ. En local, depuis la racine, installer `requirements-dev.txt` sous Python 3.12. Lancer `python -m pytest -q` puis `python -m streamlit run src/app.py`. Les prédictions, paramètres par pli, versions et empreintes sont disponibles dans *results/optimisation_kfold/* pour l’étude principale et *results/benchmark_final/* pour la première étude.

La commande `python -m src.optimisation --output results/local_runs/kfold` reproduit le lot K-Fold (environ 1 h 30 sur quatre cœurs) ; `python -m src.statistical_tests data --output …` et `models --output …` reproduisent les tests, et `python -m src.models --output results/local_runs/benchmark` la première étude. Le lot de boosting se rejoue avec `python -m src.boosting_benchmark --output results/local_runs/boosting` (environ 4 min), puis `python -m src.boosting_figures` régénère les deux figures. Le PDF se reconstruit avec `PANDOC_PDF_ENGINE=weasyprint python -m src.build_report` et se contrôle avec `python -m src.build_report --verify`.

# Conclusion et perspectives

**Ce que montre l’étude.** Les six classifieurs du cours ont été optimisés par GridSearchCV ou RandomizedSearchCV avec un K-Fold à cinq plis groupés par année, puis comparés sur 2024 avec les mêmes métriques. L’optimisation améliore nettement l’arbre et K-NN en validation croisée ; elle apporte un gain plus modeste à la forêt, au SVM et à Naïve Bayes. Le test de Friedman rejette l’égalité des six modèles sur les plis, mais les écarts entre les meilleurs sur 2024 restent de l’ordre de 0,01 d’AP et dans l’incertitude d’une saison. Le SVM polynomial retenu, au seuil 0,20, retrouve 69 % des détections de 2025, au prix de 3 708 fausses alertes. Sur les mêmes plis, XGBoost et AdaBoost ne dépassent pas le SVM en 2024 : AP 0,107 et 0,101 contre 0,112, et même F1 au meilleur seuil (0,178). XGBoost a pourtant la meilleure AP en validation croisée (0,544) : cet avantage ne se transfère pas à 2024. Ce résultat négatif est informatif : le boosting ne compense ni le faible signal ni le changement de prévalence.

**Ce qui limite la portée.** La validation 2024 a une prévalence (7,6 %) très différente du train (13 % à 43 % selon l’année), et les relations apprises se transfèrent mal d’une saison à l’autre, comme le montrent les importances négatives de la forêt. Les cellules voisines d’un même jour partagent la même météo : les observations ne sont pas indépendantes et les p-values sont optimistes. La météo du jour observé est utilisée, ce qui interdit une lecture prévisionnelle directe.

**Réponses aux questions de recherche.** *Q1* : oui, l’humidité, le déficit de pression de vapeur, la température et les indices FFMC/FWI diffèrent nettement (effets moyens de Mann–Whitney, |r| ≈ 0,32 à 0,36), alors que le vent a un effet négligeable ; le mois et le quartile de FWI sont associés à la cible (V de Cramér 0,27). *Q2* : l’optimisation apporte un gain net aux modèles qui surapprennent ou sous-lissent par défaut (arbre +0,18 d’AP en validation croisée, K-NN +0,13) et un gain modeste aux autres (+0,02 à +0,03) ; le test de Friedman rejette l’égalité des six modèles, sans départager les trois premiers. *Q3* : la règle retenue atteint sur 2025 un rappel de 0,692 pour une précision de 0,173 (AP 0,187 contre 0,133 pour le hasard) : utile pour cibler la surveillance, insuffisante pour une alerte autonome. *Q4* : température moyenne, vent, sécheresse profonde (DC) et VPD dominent l’importance par permutation, ce qui est cohérent avec la physique du feu ; le vent, d’effet négligeable en analyse univariée, devient utile combiné aux autres variables.

## Limites et considérations éthiques

- **Cible imparfaite.** Une détection satellitaire n’est pas un incendie confirmé et une absence de détection n’est pas une absence de feu (nuages, petits feux, passages du satellite).
- **Échantillon construit.** Les négatifs sont échantillonnés par le producteur : les taux observés ne sont pas ceux du territoire et la probabilité affichée n’est pas un risque absolu.
- **Dépendances.** Les cellules voisines d’un même jour partagent la météo ; les p-values sont optimistes et les tailles d’effet sont l’information principale.
- **Test ouvert deux fois.** La saison 2025 a servi à évaluer deux décisions successives. Les deux résultats sont publiés et aucun réglage ne vient de 2025, mais la seconde étude a été conçue en connaissant le premier résultat.
- **Une saison par étape.** Le modèle est choisi sur une seule saison et testé sur une seule autre. Les intervalles du chapitre 4 montrent qu’une saison ne suffit pas à départager les meilleurs modèles.
- **Usage responsable.** L’outil sert l’analyse rétrospective. Une fausse alerte mobilise des moyens, une détection manquée peut coûter des vies : le seuil d’un usage réel doit être fixé avec les services de protection civile, et le modèle ne doit pas servir à stigmatiser des communes ou des populations.

**Perspectives.** Une utilisation opérationnelle demanderait des prévisions météorologiques au lieu des observations du jour, une validation sur plusieurs saisons futures, un seuil choisi avec les gestionnaires selon le coût réel d’une détection manquée, et un suivi de la dérive des variables d’une année à l’autre.

# Références {.unnumbered}

::: {.references}

[]{#ref-1}\[1\] Curt T., Aini A., Dupire S. (2020). Fire Activity in Mediterranean Forests (The Algerian Case). *Fire*, 3(4), 58. [doi:10.3390/fire3040058](https://doi.org/10.3390/fire3040058)

[]{#ref-2}\[2\] Meddour-Sahar O., González-Cabán A., Meddour R., Derridj A. (2013). Wildfire management policies in Algeria: present and future needs. USDA Forest Service. [Treesearch 44546](https://research.fs.usda.gov/treesearch/44546)

[]{#ref-3}\[3\] Al Jazeera (11 août 2021). ‘Martyrs’: Algeria wildfire toll rises to 65, 28 of them soldiers. [Article](https://www.aljazeera.com/news/2021/8/11/wildfires-algeria-soldiers-climate)

[]{#ref-4}\[4\] Jain P., Coogan S. C. P., Subramanian S. G., Crowley M., Taylor S., Flannigan M. D. (2020). A review of machine learning applications in wildfire science and management. *Environmental Reviews*, 28(4), 478–505. [doi:10.1139/er-2020-0019](https://doi.org/10.1139/er-2020-0019)

[]{#ref-5}\[5\] Abid F., Izeboudjen N. (2020). Predicting Forest Fire in Algeria Using Data Mining Techniques: Case Study of the Decision Tree Algorithm. *Advances in Intelligent Systems and Computing*, 363–370. [doi:10.1007/978-3-030-36674-2_37](https://doi.org/10.1007/978-3-030-36674-2_37)

[]{#ref-6}\[6\] Zaidi A. (2023). Predicting wildfires in Algerian forests using machine learning models. *Heliyon*, 9(7), e18064. [doi:10.1016/j.heliyon.2023.e18064](https://doi.org/10.1016/j.heliyon.2023.e18064)

[]{#ref-7}\[7\] Roberts D. R., Bahn V., Ciuti S. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)

[]{#ref-8}\[8\] Kaufman S., Rosset S., Perlich C., Stitelman O. (2012). Leakage in data mining. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21. [doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)

[]{#ref-9}\[9\] Schroeder W., Oliva P., Giglio L., Csiszar I. A. (2014). The New VIIRS 375 m active fire detection data product. *Remote Sensing of Environment*, 143, 85–96. [doi:10.1016/j.rse.2013.12.008](https://doi.org/10.1016/j.rse.2013.12.008)

[]{#ref-10}\[10\] Muñoz-Sabater J., Dutra E., Agustí-Panareda A. et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13(9), 4349–4383. [doi:10.5194/essd-13-4349-2021](https://doi.org/10.5194/essd-13-4349-2021)

[]{#ref-11}\[11\] Didan K. (2021). MODIS/Terra Vegetation Indices 16-Day L3 Global 250m SIN Grid V061. NASA LP DAAC. [doi:10.5067/MODIS/MOD13Q1.061](https://doi.org/10.5067/MODIS/MOD13Q1.061)

[]{#ref-12}\[12\] Van Wagner C. E. (1987). *Development and Structure of the Canadian Forest Fire Weather Index System*. Forestry Technical Report 35, Canadian Forestry Service, Ottawa.

[]{#ref-13}\[13\] Yeo I.-K., Johnson R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, 87(4), 954–959. [doi:10.1093/biomet/87.4.954](https://doi.org/10.1093/biomet/87.4.954)

[]{#ref-14}\[14\] Holm S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

[]{#ref-15}\[15\] Shapiro S. S., Wilk M. B. (1965). An analysis of variance test for normality (complete samples). *Biometrika*, 52(3-4), 591–611. [doi:10.1093/biomet/52.3-4.591](https://doi.org/10.1093/biomet/52.3-4.591)

[]{#ref-16}\[16\] Mann H. B., Whitney D. R. (1947). On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other. *The Annals of Mathematical Statistics*, 18(1), 50–60. [doi:10.1214/aoms/1177730491](https://doi.org/10.1214/aoms/1177730491)

[]{#ref-17}\[17\] Kruskal W. H., Wallis W. A. (1952). Use of Ranks in One-Criterion Variance Analysis. *Journal of the American Statistical Association*, 47(260), 583–621. [doi:10.1080/01621459.1952.10483441](https://doi.org/10.1080/01621459.1952.10483441)

[]{#ref-18}\[18\] Pearson K. (1900). On the criterion that a given system of deviations from the probable […] can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine*, 50(302), 157–175. [doi:10.1080/14786440009463897](https://doi.org/10.1080/14786440009463897)

[]{#ref-19}\[19\] Spearman C. (1904). The Proof and Measurement of Association between Two Things. *The American Journal of Psychology*, 15(1), 72–101. [doi:10.2307/1412159](https://doi.org/10.2307/1412159)

[]{#ref-20}\[20\] Friedman M. (1937). The Use of Ranks to Avoid the Assumption of Normality Implicit in the Analysis of Variance. *Journal of the American Statistical Association*, 32(200), 675–701. [doi:10.1080/01621459.1937.10503522](https://doi.org/10.1080/01621459.1937.10503522)

[]{#ref-21}\[21\] McNemar Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*, 12(2), 153–157. [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996)

[]{#ref-22}\[22\] Benjamini Y., Hochberg Y. (1995). Controlling the False Discovery Rate. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)

[]{#ref-23}\[23\] Pedregosa F., Varoquaux G., Gramfort A. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. [Article](https://jmlr.org/papers/v12/pedregosa11a.html)

[]{#ref-24}\[24\] Cover T., Hart P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. [doi:10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964)

[]{#ref-25}\[25\] Quinlan J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81–106. [doi:10.1007/BF00116251](https://doi.org/10.1007/BF00116251)

[]{#ref-26}\[26\] Breiman L., Friedman J. H., Olshen R. A., Stone C. J. (1984, rééd. 2017). *Classification and Regression Trees*. [doi:10.1201/9781315139470](https://doi.org/10.1201/9781315139470)

[]{#ref-27}\[27\] Breiman L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

[]{#ref-28}\[28\] Domingos P., Pazzani M. (1997). On the Optimality of the Simple Bayesian Classifier under Zero-One Loss. *Machine Learning*, 29(2-3), 103–130. [doi:10.1023/A:1007413511361](https://doi.org/10.1023/A:1007413511361)

[]{#ref-29}\[29\] Cortes C., Vapnik V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. [doi:10.1007/BF00994018](https://doi.org/10.1007/BF00994018)

[]{#ref-30}\[30\] Platt J. (2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, MIT Press, chapitre 5.

[]{#ref-31}\[31\] Chen T., Guestrin C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD Conference*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

[]{#ref-32}\[32\] Freund Y., Schapire R. E. (1997). A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting. *Journal of Computer and System Sciences*, 55(1), 119–139. [doi:10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504)

[]{#ref-33}\[33\] Saito T., Rehmsmeier M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432. [doi:10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432)

[]{#ref-34}\[34\] Efron B. (1979). Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, 7(1), 1–26. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)

[]{#ref-35}\[35\] Lundberg S. M., Lee S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)

**Ressources du projet.** [Cahier du mini-projet](https://github.com/hosniadilemp-a11y/DataMiningProjectPage) · [Jeu de données](https://www.kaggle.com/datasets/abdelmaleknedjar/algeria-wildfire-risk-121k-labelled-cell-days) et [dictionnaire du producteur](https://github.com/Abdelmalek05/fire-detection-model/blob/0755f4e47f54a9e582b4f53d28f2a610098bbf1c/docs/DATASET.md) (CC BY 4.0, attributions complètes dans *docs/SOURCES.md*) · Documentation : [validation croisée scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html), [test binomial exact](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) et [Kruskal–Wallis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html) dans SciPy.

:::

# Annexe — Première étude : validation chronologique {.unnumbered}

## A.1 Évaluation chronologique {.unnumbered}

Chaque pli interne valide une année entière de 2019 à 2023 en n’apprenant que sur les années antérieures, ce qui empêche d’apprendre sur le futur. Le choix interne maximise le F1 moyen de la classe 1 au seuil 0,50 ; imputation médiane, standardisation et pondérations sont apprises dans chaque pli. La validation 2024 compare ensuite les six modèles aux seuils 0,20, 0,35 et 0,50 (à égalité : seuil le plus élevé, puis ordre alphabétique). Cette règle était fixée avant la comparaison, et l’artefact gagnant a été gelé dans Git avant l’ouverture de 2025, sans réajustement sur 2012–2024. L’examen répété de 2024 limite toutefois l’indépendance de toute estimation sur cette saison.

## A.2 Qu’apprend-on avec un K-Fold classique ? {.unnumbered}

Après le gel, GridSearchCV avec KFold à cinq plis mélangés (graine 42) a été exécuté sur les 104 979 lignes du train, avec les grilles, budgets, pipelines et seuil 0,50 du benchmark et les paramètres déjà gelés. Les deux premières colonnes donnent les F1 moyens apprentissage et validation du KFold ; la dernière reprend les validations annuelles de cette première étude.

{{KFOLD|F1 moyen en K-Fold mélangé et en validation chronologique.}}

Pour la forêt, le F1 mélangé atteint 0,563 contre 0,430 en chronologique ; l’écart s’inverse pour le SVM. Les plis mélangés partagent des saisons entre apprentissage et validation, alors que la validation chronologique mesure le transfert à une année ultérieure ; cohortes et tailles d’apprentissage changent aussi, si bien qu’aucun biais unique ne peut être isolé. L’écart apprentissage–validation de K-NN (≈ 0,073) suggère une sensibilité aux observations d’apprentissage ; GaussianNB obtient ≈ 0,507 des deux côtés, ce qui ne prouve pas la généralisation à un autre climat. Aucune décision ne découle de ce diagnostic.

## A.3 Expérience secondaire K-NN et ACP {.unnumbered}

La version d’origine d’IASD12 utilisait 25 entrées (dont la normale NDVI, exclue du protocole), transformait la partition 2025 et choisissait k et l’ACP sur 2024. Le lot corrigé par SIAD03 (`src/knn_acp_kfold.py`) garde sa démarche, imputation médiane, standardisation, ACP à 90, 95 ou 97 % de variance (9, 12 ou 14 composantes sur le train) puis K-NN, avec les 24 variables, un `Pipeline` par pli et un choix par K-Fold groupé par année sur l’AP ; 2025 n’est jamais chargé.

{{KNN_ACP|K-NN avec et sans ACP : meilleur réglage de chaque variante.}}

L’ACP ne fait pas gagner d’AP : le meilleur réglage reste le K-NN sans ACP à k = 401 (AP 2024 0,103, ROC-AUC 0,623, F1 0,183 au seuil 0,25), au niveau du K-NN optimisé du benchmark. La décision gelée n’est pas modifiée.

## A.4 Variabilité entre saisons {.unnumbered}

{{PLIS|Première étude : F1 par saison de validation.}}

Chaque colonne annuelle donne le F1 au seuil 0,50 en validant sur cette seule année ; la moyenne pondère également les saisons et l’écart type (n − 1) décrit les cinq scores (ce n’est pas un intervalle de confiance). Population de cellules et fréquence des positifs varient entre saisons, ce qui modifie le F1 à hyperparamètres égaux.

## A.5 Effet du nombre de lignes {.unnumbered}

{{TAILLES|Première étude : F1 2024 selon le nombre de lignes d’ajustement.}}

Expérience postérieure au gel : trois tirages stratifiés par taille (graines 42 à 44), paramètres publiés, validation 2024 entière, temps moyens en secondes. Aucune décision publiée n’est modifiée.

## A.6 Six familles et coût de recherche {.unnumbered}

**Zero-R** prédit la classe majoritaire, sans hyperparamètre. **GaussianNB** (lois gaussiennes, hypothèse fragilisée par les corrélations météo) : le lissage de variance explore 14 valeurs de 10⁻¹² à 10 et retient 1 (F1 2024 : 0,176681 pour le lot historique à sept candidats, 0,173585 pour la grille étendue). **K-NN** (15/45 voisins, Manhattan/euclidienne, poids uniformes/inverses) retient 15 voisins euclidiens uniformes. **SVM** (linéaire, RBF, polynomial de degré 2, scores calibrés sur l’apprentissage) retient le noyau linéaire, C = 0,1. **L’arbre** (Gini/entropie, profondeur, feuilles, élagage) retient Gini, profondeur 10, 80 par feuille, alpha 0,0002. **La forêt** retient 32 arbres, profondeur 10, 50 par feuille, fraction 0,4 et classes équilibrées.

Pour maîtriser le coût, chaque ajustement de K-NN est plafonné à 12 000 lignes et celui du SVM à 3 500 (tirage stratifié, graine 42) ; les autres modèles utilisent tout le train et les validations restent entières.

{{COUTS|Première étude : temps de calcul.}}

Temps muraux : grille complète, entraînement final, scores des 8 423 lignes (selon la machine).

## A.7 Comparaison sur 2024 {.unnumbered}

Même cohorte et seuil 0,50 pour chaque ligne. L’accuracy équilibrée moyenne sensibilité et spécificité ; l’AP suit la définition non interpolée de scikit-learn.

{{SCORES|Première étude : métriques 2024 au seuil 0,50.}}

{{CONFUSIONS|Première étude : matrices de confusion 2024 au seuil 0,50.}}

![Discrimination sur les scores de validation. Les pointillés indiquent la diagonale ROC et la prévalence pour la précision-rappel.](results/benchmark_final/courbes_2024.png){width=52%}

La régression logistique et HistGradientBoosting conservent leurs lots 2024 (F1 0,1847 et 0,1673 à 0,50). Zero-R dépasse 92 % d’accuracy en prédisant toujours zéro et manque les 643 positifs ; l’arbre et la forêt pondérés améliorent le rappel au prix de davantage de fausses alertes.

## A.8 Décision de la première étude et test 2025 {.unnumbered}

La première règle gelée est le SVM linéaire (C = 0,1, 3 500 observations) au seuil 0,20. Sur 2024, son F1 y vaut 0,177, contre 0,176 au seuil 0,35. Malgré ces F1 proches, descendre de 0,35 à 0,20 retrouve 216 détections de plus pour 2 216 fausses alertes supplémentaires.

{{ALERTES_1|Première décision : effet du seuil sur 2024.}}

Mesurée sur 2025 après vérification des empreintes SHA-256 de l’artefact, de la configuration et du CSV, cette règle retrouve 900 des 1 122 détections avec 4 814 fausses alertes (précision 0,158, rappel 0,802, F1 0,263, ROC-AUC 0,610, AP 0,178). Le chapitre 5 la compare à la décision retenue.

![Première décision (SVM linéaire, seuil 0,20) mesurée sur 2025.](docs/confusion_2025.png){width=34%}

## A.9 Sensibilités de la première étude {.unnumbered}

À lissage GaussianNB fixé à 1, nous avons réduit les variables sur les cinq mêmes plis annuels, en conservant imputation, échelle et seuil. Le tableau donne la moyenne des scores annuels.

{{ABLATION|Première étude : scores moyens de GaussianNB selon les variables conservées.}}

L’ajout d’historique, d’indices et de végétation améliore peu le F1 moyen par rapport à la météo seule, et l’AP moyenne est même supérieure avec les seules mesures du jour : ces variables sont en partie redondantes pour GaussianNB. Au seuil 0,50, le F1 de ce modèle tombe de 0,410 en validation interne à 0,174 en 2024, où les détections sont plus rares. Pour la régression logistique de cette étude, permuter FWI ou la température moyenne *à l’intérieur des mois* abaisse l’AP de 0,04 environ.

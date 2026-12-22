# Wildfire Atlas

Avec Python 3.12, depuis la racine du dépôt sous Windows PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

Ouvrir l’URL locale affichée dans le terminal. Depuis un environnement Python activé, la commande de lancement est `python -m streamlit run src/app.py`.

| Espace | Travail proposé |
|---|---|
| Command Center | Situer les observations sur la carte, consulter la couverture du CSV et suivre les deux classes par saison d’entraînement. |
| Data Explorer | Filtrer années, mois, zones, classes et plage météo. Examiner les distributions, les valeurs manquantes et les corrélations, puis exporter la sélection. |
| Geo Intelligence | Ajuster la période, survoler une cellule, zoomer et consulter ses coordonnées et ses effectifs dans le tableau. |
| Model Arena | Quatre vues : optimisation K-Fold des six modèles (avant et après, courbes, matrice de confusion à seuil réglable, tests de Friedman et McNemar), test final 2025, alertes 2024 du modèle retenu, comparaison élargie au seuil 0,50. |
| Prediction Studio | Choisir le pipeline, partir d’une observation réelle ou d’une saisie libre, régler par curseur les huit variables les plus influentes et lire aussitôt la classe, la probabilité et sa tranche. Comparer les six modèles ou tracer la probabilité selon une variable. Charger un CSV de 24 colonnes pour classer des observations en lot et télécharger les prédictions. |
| Explainability | Choisir un pipeline, consulter le beeswarm et l’importance moyenne SHAP sur la validation 2024, puis décomposer la dernière observation soumise au studio. |
| Scientific Insights | Consulter le protocole, les contrôles du CSV, les tests statistiques et la comparaison des températures et humidités avec ou sans appariement mensuel. |
| Key Findings | Lire cinq constats chiffrés, calculés à partir des résultats publiés. |
| Team | Consulter les rôles et la matrice des contributions, par code étudiant. |

## Données et limites

Les cartes agrègent les coordonnées observées par cellule. Le rayon représente le nombre de cellules-jours, la couleur la part des observations avec détection. Les contours de contexte proviennent du jeu de données public Natural Earth [Admin 0, 1:110m](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson). Ils sont fournis localement et leur résolution limite la précision du littoral.

Conserver le CSV brut dans data/raw/, le protocole dans config/ et les lots versionnés dans results/. Le studio propose les six pipelines optimisés par K-Fold (results/optimisation_kfold/), chacun à son seuil fixé sur 2024 ; la décision gelée, le SVM polynomial au seuil 0,20, vient en tête. Les deux modèles de boosting (results/boosting/, pipelines ColumnTransformer) suivent au seuil 0,50. La case « Inclure les pipelines du premier benchmark » ajoute les modèles historiques, dont la première décision (SVM linéaire au seuil 0,20). Le rapport présente l’évaluation sur 2025.

## Organisation

L’entrée Streamlit est src/app.py. Le module src/ui/shell.py porte la navigation, atlas.css les styles, geography.py la carte, pages.py la synthèse et le protocole, model_pages.py les espaces modèles et prédiction, prediction_enhanced.py l’import CSV et l’export du studio, shap_page.py l’espace Explicabilité. Les données et les artefacts sont chargés par services.py. Les tranches de score et le back-end SHAP résident dans src/explainability/. Les distributions et corrélations sont partagées avec la démo autonome dans src/eda_view.py.

[Ordinateur](interface-bureau.png) · [Tablette](interface-tablette.png) · [Mobile](interface-mobile.png) (premières versions) · Captures de décembre 2026 : [Prediction Studio](captures/prediction-studio.png) · [Model Arena](captures/model-arena-test-2025.png) · [Key Findings](captures/key-findings.png) · [Data Explorer](captures/data-explorer.png)

## Vérifier une observation et un résultat

Les sélections de Data Explorer sont conservées pendant la navigation. « Réinitialiser les filtres » rétablit l’ensemble du train. Le survol d’une case de Spearman indique le nombre de paires complètes. L’histogramme affiche son effectif échantillonné.

Dans la vue « Comparaison élargie (seuil 0,50) », Model Arena réunit les six classifieurs du premier benchmark, les deux supplémentaires et les deux modèles de boosting (XGBoost, AdaBoost). Pour GaussianNB, le classement et les courbes utilisent le benchmark final qui reproduit run_01 (F1 0,173585). Le benchmark antérieur obtenait 0,176681. L’accuracy de Zero-R atteint 92,37 % en classant toutes les lignes en 0, avec 643 détections manquées.

Dans le studio, les libellés précisent les unités établies ou signalent leur incertitude. Une incompatibilité de version ou de schéma interrompt le chargement. Les contrôles sur les entrées précèdent la classification. Les probabilités concernent la classe de l’observation dans cet échantillon. Le formulaire affiche le seuil de la décision binaire du modèle et la tranche contenant le score. Les coupures 0,20, 0,35 et 0,50 reprennent les seuils expérimentés sur 2024. Une même tranche peut regrouper des observations classées différemment selon le pipeline choisi.

Dans Explainability, le beeswarm représente les contributions individuelles et la barre leur amplitude absolue moyenne sur les observations complètes affichées de 2024. Le fond empirique est échantillonné sur le train. Les explications par permutation sont approximatives. Leur somme peut reproduire fidèlement le score alors que le partage entre indices météo corrélés dépend des ordres et du fond. Le waterfall conserve le modèle de l’observation soumise au studio.

## Recette avant le rendu

1. Lancer l’application en local, puis ouvrir la version en ligne. Ouvrir les neuf espaces, puis répéter en écran étroit. Vérifier que les tableaux restent accessibles et que le formulaire peut être soumis.
2. Dans Data Explorer, sélectionner une année et un mois, vérifier l’effectif et exporter. Réinitialiser les filtres et comparer au total du train.
3. Dans Geo Intelligence, retirer tous les mois, puis en sélectionner un. Vérifier le message pour une sélection vide et le retour des cellules sur la carte.
4. Dans Model Arena, ouvrir les quatre vues ; dans « Comparaison élargie (seuil 0,50) », afficher la matrice et les courbes du SVM. Dans Prediction Studio, vérifier que le SVM retenu est proposé en premier au seuil 0,20, déplacer un curseur et contrôler que la probabilité, la classe et la tranche changent aussitôt.
5. Dans Prediction Studio, mode « Fichier CSV », télécharger l’exemple CSV, charger un CSV de dix observations complètes, vérifier les effectifs des tranches et relire l’export téléchargé avec un tableur. Charger ensuite un fichier volontairement tronqué et vérifier le message de rejet du schéma.
6. Dans Explainability, laisser le beeswarm et la barre se calculer (SVM : première fois plus longue, puis cachée), saisir une observation dans Prediction Studio et vérifier le waterfall dont la légende réconcilie base, contributions et score.
7. Dans Scientific Insights, comparer l’appariement annuel et mensuel. Les graphiques doivent suivre la sélection. Noter le navigateur et la largeur d’écran effectivement utilisés.

## Recette de réévaluation

Sur un même navigateur, choisir le SVM dans Prediction Studio, modifier le jour de l’année, lire la classe puis visiter une autre page et revenir. Les champs, le modèle et la classification doivent être conservés. Chaque modification d’une valeur recalcule aussitôt le résultat. Ces données sont propres à la session Streamlit.

Dans Model Arena, « Comparaison élargie (seuil 0,50) » présente les modèles à un seuil commun. « Test final 2025 » lit les résultats enregistrés de la décision retenue et, dans l’historique, de la première décision, toutes deux au seuil 0,20. Les deux taux répondent à des questions différentes : combien de positifs sont retrouvés et combien d’alertes correspondent à un positif. Dans Data Explorer, chaque coefficient de Spearman requiert au moins trois observations communes et deux variables non constantes.

Captures réelles du panneau de test publié, sur trois largeurs : [ordinateur](captures/arena-bureau.png), [tablette](captures/arena-tablette.png), [téléphone](captures/arena-mobile.png).

## Importer plusieurs cellules-jours

1. Ouvrir Prediction Studio, choisir un pipeline, puis « Fichier CSV ». Le seuil affiché s’applique à chaque ligne.
2. Télécharger l’exemple. Conserver les 24 noms de colonnes, dans l’ordre souhaité. Utiliser les unités du formulaire, un point pour les décimales et la virgule entre champs. Par défaut, chaque observation doit être complète. L’option « Accepter les mesures manquantes » applique le traitement du pipeline sélectionné. Une ligne entièrement vide est refusée. Les valeurs présentes doivent se situer dans les plages du formulaire. [Dictionnaire des unités](dictionnaire_colonnes.md)
3. Importer le fichier UTF-8 (1 Mio, 1 000 observations au maximum). Une erreur de schéma, de plage ou de cohérence interrompt le lot entier. Corriger le fichier avant de le soumettre à nouveau.
4. Vérifier le nombre d’alertes et exporter. La colonne `observation` numérote les lignes du fichier à partir de 1. L’export conserve les mesures, le nom du pipeline, son seuil, la classe et le score. Un export complet peut être réimporté. Seules les mesures entrent dans le pipeline et toutes les colonnes de résultat sont recalculées. L’inférence s’exécute en mémoire avec le pipeline sauvegardé.

Dans Model Arena, « Alertes du modèle retenu (2024) » présente les trois seuils au niveau de la saison et les erreurs mensuelles au seuil retenu. Dans le tableau de fiabilité, comparer le score moyen à la fraction positive du même intervalle et lire l’effectif avant d’interpréter l’écart.

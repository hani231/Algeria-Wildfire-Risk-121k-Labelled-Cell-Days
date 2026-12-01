"""Optimisation K-Fold (K = 5) des six classifieurs obligatoires, avant/après réglage.

Ce lot complète le benchmark chronologique publié dans ``results/benchmark_final``
sans le modifier. Il répond à l'exigence du cahier des charges : une recherche
systématique (GridSearchCV ou RandomizedSearchCV) avec validation croisée K-Fold,
K >= 5, pour chaque modèle réglable.

Protocole (fixé avant toute lecture de la validation 2024 et du test 2025) :

* Données : uniquement le train 2012–2023 pour la recherche ; 2024 pour comparer
  les modèles et fixer le seuil ; 2025 n'est jamais chargé par ce module.
* Plis : ``StratifiedGroupKFold(n_splits=5)`` avec l'année comme groupe. Toutes
  les lignes d'une même année restent dans le même pli : deux cellules voisines
  observées le même jour (même épisode météorologique) ne peuvent pas être l'une
  en apprentissage et l'autre en contrôle. La stratification équilibre la part
  de détections entre plis.
* Prétraitement : imputation médiane, mise à l'échelle et discrétisation sont
  des étapes du ``Pipeline`` ; elles sont donc réapprises dans chaque pli.
* Critère de réglage : Average Precision (aire sous la courbe précision-rappel)
  moyenne sur les cinq plis. Elle ne dépend pas d'un seuil, alors que la part de
  détections varie de 13 % à 43 % selon les années du train ; le F1 à 0,5
  dépendrait surtout de cette prévalence.
* Sélection finale : Average Precision 2024 parmi les six modèles, puis seuil
  maximisant le F1 2024 sur une grille de pas 0,05. Aucun réajustement ensuite.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, MinMaxScaler, PowerTransformer,
                                   RobustScaler, StandardScaler)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.preprocessing import CONFIG, development_inputs, read_protocol
from src.siad03_extensions.data import FORBIDDEN, ROOT, new_output, write_json
from src.siad03_extensions.evaluation import metrics

LOT = ROOT / 'results/optimisation_kfold'
MANDATORY = ('Zero-R', 'GaussianNB', 'DecisionTree', 'Random Forest', 'K-NN', 'SVM')
N_SPLITS = 5
SEED = 42
# Le SVM à noyau a un coût quadratique : 10 000 lignes stratifiées par ajustement.
CAPS = {'SVM': 10_000}
THRESHOLDS = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2))
SELECTION_METRIC = 'average_precision'
SCORING = {
    'average_precision': 'average_precision',
    'roc_auc': 'roc_auc',
    'f1': 'f1',
    'f1_macro': 'f1_macro',
    'f1_weighted': 'f1_weighted',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'balanced_accuracy': 'balanced_accuracy',
    'accuracy': 'accuracy',
}
# Scores d'apprentissage utiles au diagnostic de surapprentissage, sauf pour K-NN
# (prédire 84 000 lignes d'apprentissage par candidat serait coûteux et peu informatif).
TRAIN_SCORES = {'GaussianNB': True, 'DecisionTree': True, 'Random Forest': True,
                'K-NN': False, 'SVM': True, 'Zero-R': True}


def _pipe(model, scaler='passthrough'):
    return Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                     ('transform', scaler), ('clf', model)])


def default_pipeline(name, seed=SEED):
    """Configuration « avant optimisation » : hyperparamètres par défaut de scikit-learn.

    Le prétraitement minimal reste celui qu'exige l'algorithme (standardisation
    pour les méthodes fondées sur des distances ou des marges).
    """
    return {
        'Zero-R': _pipe(DummyClassifier(strategy='prior')),
        'GaussianNB': _pipe(GaussianNB()),
        'DecisionTree': _pipe(DecisionTreeClassifier(random_state=seed)),
        'Random Forest': _pipe(RandomForestClassifier(random_state=seed, n_jobs=1)),
        'K-NN': _pipe(KNeighborsClassifier(), StandardScaler()),
        'SVM': _pipe(SVC(random_state=seed, cache_size=1000), StandardScaler()),
    }[name]


def search_space(name, seed=SEED):
    """Pipeline, espace de recherche, type de recherche et nombre d'itérations.

    Les espaces suivent les notions du cours pour chaque algorithme :

    * K-NN : valeur de K (impaire, de 5 à 201), distance de Manhattan (p=1) ou
      euclidienne (p=2), vote uniforme ou pondéré par la distance, et trois
      normalisations (Z-score, Min-Max, robuste médiane/IQR).
    * Arbre : critère Gini ou entropie (gain d'information), profondeur,
      effectif minimal par feuille (pré-élagage) et ``ccp_alpha`` (post-élagage
      coût-complexité), pondération des classes.
    * Random Forest : nombre d'arbres, profondeur, feuilles, nombre de variables
      tirées à chaque nœud, critère, pondération par échantillon bootstrap.
    * Naïve Bayes : GaussianNB (lissage de variance, avec ou sans
      transformation de Yeo-Johnson qui rapproche les distributions asymétriques
      de la gaussienne) et CategoricalNB sur variables discrétisées par
      quantiles avec lissage de Laplace/Lidstone ``alpha``.
    * SVM : noyaux linéaire, RBF et polynomial ; C, gamma, degré.
    """
    if name == 'Zero-R':
        return _pipe(DummyClassifier(strategy='prior')), [{}], 'grid', None
    if name == 'GaussianNB':
        grid = [
            {'transform': ['passthrough', PowerTransformer()],
             'clf': [GaussianNB()], 'clf__var_smoothing': list(np.logspace(-11, -3, 5))},
            {'transform': [KBinsDiscretizer(encode='ordinal', strategy='quantile',
                                            quantile_method='averaged_inverted_cdf')],
             'transform__n_bins': [5, 10, 20],
             'clf': [CategoricalNB(min_categories=20)], 'clf__alpha': [0.1, 1.0, 10.0]},
        ]
        return _pipe(GaussianNB()), grid, 'grid', None
    if name == 'DecisionTree':
        grid = {'clf__criterion': ['gini', 'entropy'],
                'clf__max_depth': [4, 6, 8, 12, 16, None],
                'clf__min_samples_leaf': [10, 50, 200],
                'clf__ccp_alpha': [0.0, 1e-4, 1e-3],
                'clf__class_weight': [None, 'balanced']}
        return _pipe(DecisionTreeClassifier(random_state=seed)), grid, 'grid', None
    if name == 'Random Forest':
        dist = {'clf__n_estimators': [100, 200],
                'clf__max_depth': [8, 12, 16, None],
                'clf__min_samples_leaf': [5, 20, 50],
                'clf__max_features': ['sqrt', 0.5],
                'clf__criterion': ['gini', 'entropy'],
                'clf__class_weight': [None, 'balanced_subsample']}
        model = RandomForestClassifier(random_state=seed, n_jobs=1, max_samples=0.5)
        return _pipe(model), dist, 'random', 20
    if name == 'K-NN':
        grid = {'transform': [StandardScaler(), MinMaxScaler(), RobustScaler()],
                'clf__n_neighbors': [5, 15, 31, 51, 101, 201],
                'clf__weights': ['uniform', 'distance'],
                'clf__p': [1, 2]}
        return _pipe(KNeighborsClassifier(algorithm='brute'), StandardScaler()), grid, 'grid', None
    if name == 'SVM':
        scalers = [StandardScaler(), PowerTransformer()]
        grid = [
            {'transform': scalers, 'clf__kernel': ['linear'], 'clf__C': [0.01, 0.1, 1, 10]},
            {'transform': scalers, 'clf__kernel': ['rbf'], 'clf__C': [0.1, 1, 10, 100],
             'clf__gamma': ['scale', 0.01, 0.1]},
            {'transform': scalers, 'clf__kernel': ['poly'], 'clf__degree': [2, 3],
             'clf__C': [0.1, 1, 10], 'clf__gamma': ['scale'], 'clf__coef0': [1.0]},
        ]
        model = SVC(class_weight='balanced', random_state=seed, cache_size=1000)
        return _pipe(model, StandardScaler()), grid, 'grid', None
    raise KeyError(name)


def kfold_splits(train, seed=SEED, n_splits=N_SPLITS):
    """K-Fold stratifié par blocs d'années, sur le train 2012–2023 uniquement."""
    if not train.year.between(2012, 2023).all() or not train.split.eq('train').all():
        raise ValueError('La validation croisée doit rester dans le train 2012–2023.')
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(train, train.label, groups=train.year))
    for fit, check in folds:
        if set(train.year.iloc[fit]) & set(train.year.iloc[check]):
            raise AssertionError('Une année figure dans deux plis.')
    return folds


def capped(indices, y, cap, seed=SEED):
    """Sous-échantillon stratifié des lignes d'ajustement (jamais des lignes de contrôle)."""
    indices = np.asarray(indices)
    if cap is None or len(indices) <= cap:
        return indices
    chosen, _ = train_test_split(indices, train_size=cap, stratify=y.iloc[indices], random_state=seed)
    return np.sort(chosen)


def check_features(features):
    leak = FORBIDDEN.intersection(features) | {'date', 'lat', 'lon', 'split'}.intersection(features)
    if leak:
        raise ValueError(f'Variables interdites dans X : {sorted(leak)}')
    return list(features)


def positive_scores(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def best_threshold(y, score, thresholds=THRESHOLDS):
    """Seuil de F1 maximal sur 2024 ; égalité : seuil le plus élevé (moins d'alertes)."""
    rows = [dict(threshold=float(t), **metrics(y, score, t)) for t in thresholds]
    table = pd.DataFrame(rows)
    best = table.sort_values(['f1', 'threshold'], ascending=[False, False]).iloc[0]
    return float(best.threshold), table


def extended_metrics(y, score, threshold):
    """Métriques du cours (accuracy, P, R, F1, macro/weighted F1, ROC-AUC, PR-AUC)."""
    from sklearn.metrics import f1_score
    base = metrics(y, score, threshold)
    pred = (np.asarray(score) >= threshold).astype(int)
    base['f1_macro'] = f1_score(y, pred, average='macro', zero_division=0)
    base['f1_weighted'] = f1_score(y, pred, average='weighted', zero_division=0)
    base['threshold'] = float(threshold)
    return base


def _cv_summary(name, stage, results, index=None):
    row = dict(model=name, stage=stage)
    for key in SCORING:
        values = results[f'test_{key}'] if index is None else [
            results[f'split{i}_test_{key}'][index] for i in range(N_SPLITS)]
        row[f'cv_{key}_mean'] = float(np.mean(values))
        row[f'cv_{key}_std'] = float(np.std(values, ddof=1))
    train_key = 'train_average_precision'
    if index is None and train_key in results:
        row['train_average_precision_mean'] = float(np.mean(results[train_key]))
    elif index is not None and f'mean_{train_key}' in results:
        row['train_average_precision_mean'] = float(results[f'mean_{train_key}'][index])
    return row


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonable(params):
    return {k: (' '.join(repr(v).split()) if not isinstance(v, (int, float, str, bool, type(None))) else v)
            for k, v in params.items()}


def run(output, models=MANDATORY, n_jobs=4):
    cfg = read_protocol()
    train, val, features, _, provenance = development_inputs()
    features = check_features(features)
    if not val.year.eq(2024).all():
        raise ValueError('La validation doit contenir uniquement 2024.')
    out = new_output(output)
    X, y = train[features], train.label
    folds = kfold_splits(train)
    pd.DataFrame([dict(fold=i + 1, years_check=' '.join(map(str, sorted(set(train.year.iloc[c])))),
                       n_fit=len(f), n_check=len(c), positives_check=float(y.iloc[c].mean()))
                  for i, (f, c) in enumerate(folds)]).to_csv(out / 'folds.csv', index=False)
    scores = val[['date', 'cell_id', 'year', 'label']].copy()
    default_scores = val[['date', 'cell_id', 'year', 'label']].copy()
    cv_rows, val_rows, manifest, curves = [], [], {}, []
    for name in models:
        print('Recherche', name, flush=True)
        cap = CAPS.get(name)
        splits = [(capped(f, y, cap), c) for f, c in folds]
        # Avant optimisation : mêmes plis, mêmes métriques, paramètres par défaut.
        default = default_pipeline(name)
        start = perf_counter()
        base = cross_validate(default, X, y, cv=splits, scoring=SCORING, n_jobs=n_jobs,
                              return_train_score=TRAIN_SCORES[name], error_score='raise')
        cv_rows.append({**_cv_summary(name, 'défaut', base), 'seconds': perf_counter() - start})
        # Après optimisation.
        estimator, space, kind, n_iter = search_space(name)
        common = dict(scoring=SCORING, refit=False, cv=splits, n_jobs=n_jobs,
                      return_train_score=TRAIN_SCORES[name], error_score='raise')
        search = (RandomizedSearchCV(estimator, space, n_iter=n_iter, random_state=SEED, **common)
                  if kind == 'random' else GridSearchCV(estimator, space, **common))
        start = perf_counter()
        search.fit(X, y)
        seconds = perf_counter() - start
        res = search.cv_results_
        best = int(np.argmin(res[f'rank_test_{SELECTION_METRIC}']))
        params = res['params'][best]
        table = pd.DataFrame(res)
        table['params'] = table['params'].map(lambda p: repr(_jsonable(p)))
        table.to_csv(out / f'{name}_cv.csv', index=False)
        cv_rows.append({**_cv_summary(name, 'optimisé', res, best), 'seconds': seconds})
        # Ajustement final sur le train (plafonné à l'identique pour le SVM).
        ix = capped(np.arange(len(y)), y, cap)
        model = clone(estimator).set_params(**params)
        if name == 'SVM':
            model.set_params(clf__probability=True)
        model.fit(X.iloc[ix], y.iloc[ix])
        path = out / f'{name}.joblib'
        joblib.dump(model, path, compress=3)
        prob = positive_scores(model, val[features])
        np.testing.assert_allclose(prob, positive_scores(joblib.load(path), val[features]), rtol=0, atol=0)
        scores[name] = prob
        threshold, sweep = best_threshold(val.label, prob)
        sweep.insert(0, 'model', name)
        curves.append(sweep)
        val_rows.append(dict(model=name, stage='optimisé', operating_point='0.50',
                             **extended_metrics(val.label, prob, 0.5)))
        val_rows.append(dict(model=name, stage='optimisé', operating_point='seuil F1 2024',
                             **extended_metrics(val.label, prob, threshold)))
        # Le modèle par défaut est évalué sur 2024 pour la comparaison avant/après.
        dmodel = clone(default)
        if name == 'SVM':
            dmodel.set_params(clf__probability=True)
        dmodel.fit(X.iloc[ix], y.iloc[ix])
        dprob = positive_scores(dmodel, val[features])
        default_scores[name] = dprob
        val_rows.append(dict(model=name, stage='défaut', operating_point='0.50',
                             **extended_metrics(val.label, dprob, 0.5)))
        manifest[name] = dict(search=kind, candidates=len(res['params']), n_iter=n_iter,
                              best_params=_jsonable(params), n_fit_final=int(len(ix)),
                              fit_rows_per_fold=[int(len(f)) for f, _ in splits],
                              check_rows_per_fold=[int(len(c)) for _, c in splits],
                              cv_seconds=seconds, sha256=_digest(path), threshold_2024=threshold)
        print(name, manifest[name]['best_params'], flush=True)
    pd.DataFrame(cv_rows).to_csv(out / 'cv_summary.csv', index=False)
    pd.DataFrame(val_rows).to_csv(out / 'validation_2024.csv', index=False)
    pd.concat(curves).to_csv(out / 'thresholds_2024.csv', index=False)
    scores.to_csv(out / 'predictions_validation.csv', index=False)
    default_scores.to_csv(out / 'predictions_validation_default.csv', index=False)
    table = pd.DataFrame(val_rows)
    tuned = table[(table.stage == 'optimisé') & (table.operating_point == '0.50')].set_index('model')
    ranking = tuned.sort_values(['average_precision', 'roc_auc'], ascending=False)
    chosen = ranking.index[0]
    write_json(out / 'manifest.json', dict(
        models=manifest, features=features, n_splits=N_SPLITS, cv='StratifiedGroupKFold(groups=year)',
        selection_metric=SELECTION_METRIC, thresholds=list(map(float, THRESHOLDS)), caps=CAPS,
        raw_sha256=provenance['raw_sha256'], config_sha256=_digest(CONFIG), seed=SEED,
        python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
        pandas=pd.__version__, test_2025_loaded=False))
    write_json(out / 'decision.json', dict(
        model=chosen, threshold=manifest[chosen]['threshold_2024'],
        rule='Average Precision 2024 maximale parmi les six modèles, puis seuil de F1 2024 maximal.',
        average_precision_2024=float(ranking.loc[chosen, 'average_precision']),
        sha256=manifest[chosen]['sha256'], refit=False,
        raw_sha256=provenance['raw_sha256'], config_sha256=_digest(CONFIG)))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='*', default=list(MANDATORY))
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output, tuple(args.models), args.jobs)

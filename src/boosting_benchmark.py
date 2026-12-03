"""Benchmark complémentaire XGBoost et AdaBoost avec préparation hermétique.

Les deux pipelines embarquent un ``ColumnTransformer`` ajusté à l'intérieur de
chaque pli : imputation médiane puis standardisation des 24 mesures. La
validation 2024 sert uniquement à mesurer ; le test 2025 n'est jamais ouvert et
aucun artefact du benchmark gelé n'est réécrit. Le lot est publié dans
``results/boosting/benchmark``.
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.model_artifacts import load_pipeline, save_pipeline
from src.siad03_extensions.data import ROOT, load_development, new_output, write_json
from src.siad03_extensions.evaluation import metrics
from src.train_decision_tree import build_temporal_splits

LOT = ROOT / 'results/boosting/benchmark'
MODELS = ('XGBoost', 'AdaBoost')
SEED = 42


def preparation(features):
    """Imputation et standardisation apprises dans le pli, jamais sur la validation."""
    mesures = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
    ])
    return ColumnTransformer([('mesures', mesures, list(features))], remainder='drop')


def candidates(features):
    """Deux familles de boosting et leurs grilles réduites, fixées avant lecture de 2024."""
    def pipeline(model):
        return Pipeline([('preparation', preparation(features)), ('classifieur', model)])

    return {
        'XGBoost': (pipeline(XGBClassifier(objective='binary:logistic', eval_metric='logloss',
                                           tree_method='hist', n_jobs=1, random_state=SEED)),
                    [{'classifieur__n_estimators': [n], 'classifieur__max_depth': [depth],
                      'classifieur__learning_rate': [rate]}
                     for n, depth, rate in [(200, 3, .1), (200, 5, .05), (400, 3, .05), (200, 5, .1)]]),
        'AdaBoost': (pipeline(AdaBoostClassifier(random_state=SEED)),
                     [{'classifieur__n_estimators': [n], 'classifieur__learning_rate': [rate]}
                      for n, rate in [(30, .5), (30, 1.), (60, .5), (60, 1.)]]),
    }


def run(output):
    out = new_output(output)
    train, val, features, provenance = load_development()
    folds = build_temporal_splits(train, [2019, 2020, 2021, 2022, 2023])
    write_json(out / 'provenance.json', {**provenance, 'features': features,
        'python': platform.python_version(), 'sklearn': sklearn.__version__,
        'xgboost': xgboost.__version__,
        'selection': 'F1 moyen sur 5 plis chronologiques croissants ; seuil 0,5',
        'serialization': 'joblib sans booster + JSON portable pour XGBoost',
        'protocol_status': 'proposition_a_harmoniser', 'random_state': SEED,
        'test_evaluated': False})
    pd.DataFrame([dict(validation_year=int(train.iloc[v].year.min()),
        n_train=len(t), n_validation=len(v), train_end=str(train.iloc[t].date.max()),
        val_start=str(train.iloc[v].date.min())) for t, v in folds]).to_csv(out / 'folds.csv', index=False)
    records, searches, fitted = [], {}, {}
    for name, (estimator, grid) in candidates(features).items():
        start = time.perf_counter()
        search = GridSearchCV(estimator, grid, cv=folds,
            scoring={'f1': 'f1', 'average_precision': 'average_precision', 'roc_auc': 'roc_auc'},
            refit='f1', n_jobs=1, error_score='raise', return_train_score=True)
        search.fit(train[features], train.label)
        elapsed = time.perf_counter() - start
        model = search.best_estimator_
        artifact = out / f'{name}.joblib'
        save_pipeline(model, artifact)
        np.testing.assert_allclose(model.predict_proba(val[features]),
            load_pipeline(artifact).predict_proba(val[features]))
        pd.DataFrame(search.cv_results_).to_csv(out / f'{name}_cv.csv', index=False)
        searches[name] = dict(best_params=search.best_params_, cv_f1=search.best_score_,
            seconds=elapsed, candidates=len(search.cv_results_['params']))
        fitted[name] = model
        print(name, searches[name], flush=True)
    predictions = val[['cell_id', 'date', 'year', 'label']].copy()
    for name, model in fitted.items():
        score = model.predict_proba(val[features])[:, list(model.classes_).index(1)]
        # Les scores sont figés en float64 : la précision CSV suffit à reproduire l'inférence.
        predictions[name] = np.asarray(score, dtype=float)
        records.append(dict(model=name, **metrics(val.label, score)))
    predictions.to_csv(out / 'predictions_validation.csv', index=False)
    pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
    write_json(out / 'search_summary.json', searches)
    print(pd.DataFrame(records)[['model', 'f1', 'average_precision', 'roc_auc']].to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(LOT))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path(args.output))

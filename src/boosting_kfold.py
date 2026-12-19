"""XGBoost et AdaBoost sur les mêmes plis K-Fold que les six modèles (d'après le travail d'IASD17).

Le lot d'origine (`src/boosting_benchmark.py`, `results/boosting/benchmark`) choisit le réglage par F1 au
seuil 0,50 sur cinq plis chronologiques croissants : il est conforme (24 variables, 2025 jamais ouvert) mais
n'est pas comparable aux six modèles. Ce lot reprend ses pipelines et ses grilles, sans modification, avec
le protocole commun : StratifiedGroupKFold par année (K = 5) sur le train 2012–2023, sélection sur
l'Average Precision, puis validation 2024 au seuil de F1 maximal sur 2024. 2025 n'est jamais chargé.

    python -m src.boosting_kfold --output results/boosting_kfold   # ≈ 10 min sur 8 cœurs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

from src import optimisation as o
from src.boosting_benchmark import candidates
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output, write_json


def run(output, n_jobs=8):
    train, val, features, _, _ = development_inputs()
    features = o.check_features(features)
    if not train.year.between(2012, 2023).all() or not val.year.eq(2024).all():
        raise ValueError('Partitions inattendues : train 2012–2023 et validation 2024 seulement.')
    out = new_output(output)
    folds = o.kfold_splits(train)
    rows, cv_rows = [], []
    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    for name, (estimator, grid) in candidates(features).items():
        search = GridSearchCV(estimator, grid, scoring={'average_precision': 'average_precision', 'roc_auc': 'roc_auc'},
                              refit='average_precision', cv=folds, n_jobs=n_jobs, error_score='raise')
        search.fit(train[features], train.label)
        cv = pd.DataFrame(search.cv_results_)
        for _, r in cv.iterrows():
            cv_rows.append(dict(model=name, params=repr({k.split('__')[-1]: v for k, v in r.params.items()}),
                                ap_cv=r.mean_test_average_precision, ap_cv_std=r.std_test_average_precision,
                                roc_auc_cv=r.mean_test_roc_auc))
        best = cv.loc[search.best_index_]
        score = search.best_estimator_.predict_proba(val[features])[:, 1]
        f1s = [f1_score(val.label, score >= t, zero_division=0) for t in thresholds]
        t = float(thresholds[int(np.argmax(f1s))])
        rows.append(dict(model=name, reglage=repr({k.split('__')[-1]: v for k, v in search.best_params_.items()}),
                         ap_cv=best.mean_test_average_precision, ap_cv_std=best.std_test_average_precision,
                         roc_auc_cv=best.mean_test_roc_auc,
                         average_precision_2024=average_precision_score(val.label, score),
                         roc_auc_2024=roc_auc_score(val.label, score), seuil_f1_2024=t, f1_2024=max(f1s),
                         precision_2024=precision_score(val.label, score >= t, zero_division=0),
                         recall_2024=recall_score(val.label, score >= t)))
        print(rows[-1], flush=True)
    pd.DataFrame(cv_rows).to_csv(out / 'cv.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'validation_2024.csv', index=False)
    write_json(out / 'manifest.json', dict(
        source='d’après IASD17 (src/boosting_benchmark.py, PR 15) : mêmes pipelines et mêmes grilles',
        features=features, n_features=len(features), cv='StratifiedGroupKFold par année, K = 5',
        selection='Average Precision moyenne', sklearn=sklearn.__version__, xgboost=xgboost.__version__,
        test_2025_loaded=False, note='Lot descriptif : la décision gelée (SVM, seuil 0,20) reste inchangée.'))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    print(run(args.output, args.jobs))

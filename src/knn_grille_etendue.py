"""Extension de la grille K-NN au-delà de K = 201 (K = 301 et 401).

Mêmes plis StratifiedGroupKFold (K = 5, années entières), même score (Average Precision) et mêmes
autres hyperparamètres que src.optimisation ; seul n_neighbors change. Le train 2012–2023 seul est lu.

    python -m src.knn_grille_etendue --output results/local_runs/knn_etendu   # ≈ 18 min sur 4 cœurs
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV

from src import optimisation as o
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output

NOUVEAUX_K = [301, 401]


def run(output, n_jobs=4):
    train, _, features, _, _ = development_inputs()
    features = o.check_features(features)
    estimator, grid, _, _ = o.search_space('K-NN')
    search = GridSearchCV(estimator, dict(grid, clf__n_neighbors=NOUVEAUX_K), scoring=o.SCORING,
                          refit=False, cv=o.kfold_splits(train), n_jobs=n_jobs,
                          return_train_score=o.TRAIN_SCORES['K-NN'], error_score='raise')
    search.fit(train[features], train.label)
    table = pd.DataFrame(search.cv_results_)
    table['params'] = table['params'].map(lambda p: repr(o._jsonable(p)))
    out = new_output(output)
    table.to_csv(out / 'K-NN_cv_K301_K401.csv', index=False)
    publie = pd.read_csv(o.LOT / 'K-NN_cv.csv')
    tout = pd.concat([publie, table])
    best = tout.loc[tout.groupby('param_clf__n_neighbors').mean_test_average_precision.idxmax()]
    best[['param_clf__n_neighbors', 'mean_test_average_precision', 'std_test_average_precision',
          'params']].to_csv(out / 'meilleur_par_K.csv', index=False)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    print(run(parser.parse_args().output, parser.parse_args().jobs))

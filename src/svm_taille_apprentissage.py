"""Sensibilité du SVM retenu au nombre de lignes d'ajustement par pli.

Réglage gelé (polynomial de degré 2, C = 1, Yeo-Johnson), mêmes plis K-Fold (K = 5) et même score
que src.optimisation ; seul le plafond de lignes d'ajustement change (« 0 » = aucune limite).
Le train 2012–2023 seul est lu et le modèle gelé n'est pas modifié.

    python -m src.svm_taille_apprentissage --output results/local_runs/svm_taille 10000 20000 40000 0
"""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from src import optimisation as o
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output


def run(output, caps, n_jobs=4):
    train, _, features, _, _ = development_inputs()
    features = o.check_features(features)
    X, y = train[features], train.label
    folds = o.kfold_splits(train)
    model = joblib.load(o.LOT / 'SVM.joblib').set_params(clf__probability=False)
    out, rows = new_output(output), []
    for cap in caps:
        splits = [(o.capped(f, y, cap or None), c) for f, c in folds]
        start = perf_counter()
        res = cross_validate(clone(model), X, y, cv=splits, n_jobs=n_jobs,
                             scoring={'average_precision': 'average_precision', 'roc_auc': 'roc_auc'})
        rows.append(dict(lignes_par_ajustement=cap or 'toutes', ap_cv=res['test_average_precision'].mean(),
                         ap_cv_std=res['test_average_precision'].std(), roc_auc_cv=res['test_roc_auc'].mean(),
                         fit_s_moyen=res['fit_time'].mean(), total_s=perf_counter() - start))
        pd.DataFrame(rows).round(4).to_csv(out / 'sensibilite.csv', index=False)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('caps', type=int, nargs='+')
    args = parser.parse_args()
    print(run(args.output, args.caps))

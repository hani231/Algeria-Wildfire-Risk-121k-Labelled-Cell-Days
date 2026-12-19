"""K-NN avec et sans ACP, conforme au protocole (d'après le travail d'IASD12, notebooks 04_knn et acp).

Reprend la démarche d'origine (imputation médiane, standardisation, ACP éventuelle, K-NN) avec trois
corrections : les 24 variables de config/protocole.json uniquement (la normale NDVI est retirée),
un `Pipeline` ajusté dans chaque pli du train 2012–2023, et le choix de K et du nombre de composantes
par StratifiedGroupKFold par année (K = 5, Average Precision). La validation 2024 est mesurée une fois
avec le réglage retenu ; 2025 n'est jamais chargé.

    python -m src.knn_acp_kfold --output results/knn_acp_kfold   # ≈ 15 min sur 8 cœurs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import optimisation as o
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output, write_json

NEIGHBORS = [51, 101, 201, 401, 801]
COMPONENTS = ['passthrough', 0.90, 0.95, 0.97]  # variance expliquée conservée, comme dans l'original


def pipeline():
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()),
                     ('acp', PCA(random_state=o.SEED)), ('clf', KNeighborsClassifier())])


def grid():
    return [{'acp': [c] if c == 'passthrough' else [PCA(n_components=c, random_state=o.SEED)],
             'clf__n_neighbors': NEIGHBORS} for c in COMPONENTS]


def label(params):
    acp = params['acp']
    return 'sans ACP' if acp == 'passthrough' else f'ACP {acp.n_components:.0%}'.replace('%', ' %')


def run(output, n_jobs=8):
    train, val, features, _, _ = development_inputs()
    features = o.check_features(features)
    if not train.year.between(2012, 2023).all() or not val.year.eq(2024).all():
        raise ValueError('Partitions inattendues : train 2012–2023 et validation 2024 seulement.')
    out = new_output(output)
    search = GridSearchCV(pipeline(), grid(), scoring={'average_precision': 'average_precision', 'roc_auc': 'roc_auc'},
                          refit='average_precision', cv=o.kfold_splits(train), n_jobs=n_jobs, error_score='raise')
    search.fit(train[features], train.label)
    cv = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({'variante': cv.params.map(label), 'k': cv.param_clf__n_neighbors.astype(int),
                          'ap_cv': cv.mean_test_average_precision, 'ap_cv_std': cv.std_test_average_precision,
                          'roc_auc_cv': cv.mean_test_roc_auc})
    table.to_csv(out / 'cv.csv', index=False)
    best_per_variant = table.loc[table.groupby('variante', sort=False).ap_cv.idxmax()]
    best_per_variant.to_csv(out / 'meilleur_par_variante.csv', index=False)

    model = search.best_estimator_  # réajusté sur tout le train 2012–2023
    score = model.predict_proba(val[features])[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    f1s = [f1_score(val.label, score >= t, zero_division=0) for t in thresholds]
    t = float(thresholds[int(np.argmax(f1s))])
    validation = dict(variante=label(search.best_params_), k=int(search.best_params_['clf__n_neighbors']),
                      ap_cv=float(search.best_score_), average_precision_2024=average_precision_score(val.label, score),
                      roc_auc_2024=roc_auc_score(val.label, score), seuil_f1_2024=t, f1_2024=max(f1s),
                      precision_2024=precision_score(val.label, score >= t, zero_division=0),
                      recall_2024=recall_score(val.label, score >= t))
    pd.DataFrame([validation]).to_csv(out / 'validation_2024.csv', index=False)

    # Variance expliquée de l'ACP ajustée sur le train 2012–2023 seul (diagnostic de la démarche d'origine).
    prep = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()),
                     ('acp', PCA(random_state=o.SEED))]).fit(train[features])
    ratio = prep.named_steps['acp'].explained_variance_ratio_
    pd.DataFrame({'composante': np.arange(1, len(ratio) + 1), 'variance': ratio,
                  'cumul': np.cumsum(ratio)}).to_csv(out / 'variance_acp_train.csv', index=False)
    write_json(out / 'manifest.json', dict(
        source='d’après IASD12 (notebooks/04_knn.ipynb, notebooks/acp.ipynb, commit 39531eb)',
        features=features, n_features=len(features), cv='StratifiedGroupKFold par année, K = 5',
        selection='Average Precision moyenne', neighbors=NEIGHBORS,
        components=[str(c) for c in COMPONENTS], sklearn=sklearn.__version__, test_2025_loaded=False,
        note='Lot descriptif : la décision gelée (SVM, seuil 0,20) reste inchangée.'))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    print(run(args.output, args.jobs))

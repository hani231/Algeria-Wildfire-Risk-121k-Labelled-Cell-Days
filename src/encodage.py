"""Encodage explicite de deux variables qualitatives dérivées et ablation K-Fold.

Le mois (One-Hot) et la classe de danger FWI (ordinale, bornes EFFIS) sont calculés à partir de
`doy` et `fwi`, déjà autorisés : aucune information nouvelle n'entre, seul l'encodage change.
L'ablation compare chaque modèle optimisé avec et sans ces colonnes, sur les mêmes cinq plis K-Fold
du train 2012–2023 puis sur la validation 2024. Le modèle gelé et le test 2025 ne sont pas touchés.

    python -m src.encodage --output results/encodage_kfold
"""
import argparse
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits

from src.optimisation import CAPS, LOT, check_features, capped, kfold_splits
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output, write_json

FWI_BOUNDS = (5.2, 11.2, 21.3, 38.0, 50.0)
FWI_CLASSES = ('Très faible', 'Faible', 'Modéré', 'Élevé', 'Très élevé', 'Extrême')
# Calendrier non bissextile : en année bissextile, le mois peut être décalé d'un jour.
MONTH_EDGES = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTHS = [float(m) for m in range(1, 13)]
DERIVED = ['mois', 'classe_danger_fwi']
MODELS = ('GaussianNB', 'DecisionTree', 'Random Forest', 'K-NN', 'SVM')
SCORING = {'average_precision': 'average_precision', 'roc_auc': 'roc_auc'}
REFERENCE = '24 mesures (référence)'
ENCODED = '24 mesures + mois One-Hot + classe FWI ordinale'


def month_from_doy(doy):
    doy = np.asarray(doy, dtype=float)
    month = np.searchsorted(MONTH_EDGES[1:], doy, side='left') + 1
    return np.where(np.isnan(doy), np.nan, np.clip(month, 1, 12)).astype(float)


def fwi_class(fwi):
    fwi = np.asarray(fwi, dtype=float)
    labels = np.asarray(FWI_CLASSES, dtype=object)[np.digitize(np.nan_to_num(fwi), FWI_BOUNDS)]
    labels[np.isnan(fwi)] = np.nan
    return labels


def add_derived(frame):
    """Étape sans apprentissage : ajoute le mois et la classe de danger FWI."""
    return frame.assign(mois=month_from_doy(frame['doy']), classe_danger_fwi=fwi_class(frame['fwi']))


def encoded_pipeline(tuned, numeric):
    """Même modèle optimisé ; les 24 mesures gardent leur prétraitement, deux colonnes s'ajoutent."""
    steps = tuned.named_steps
    clf = clone(steps['clf'])
    mesures = Pipeline([(key, step if isinstance(step, str) else clone(step))
                        for key, step in (('imputer', steps['imputer']), ('transform', steps['transform']))])
    mois = make_pipeline(SimpleImputer(strategy='most_frequent'),
                         OneHotEncoder(categories=[MONTHS], handle_unknown='ignore', sparse_output=False))
    danger = [SimpleImputer(strategy='most_frequent'), OrdinalEncoder(categories=[list(FWI_CLASSES)])]
    if not isinstance(clf, CategoricalNB):  # CategoricalNB attend des codes entiers
        danger.append(MinMaxScaler())
    prep = ColumnTransformer([('mesures', mesures, list(numeric)), ('mois', mois, ['mois']),
                              ('danger', make_pipeline(*danger), ['classe_danger_fwi'])])
    return Pipeline([('derive', FunctionTransformer(add_derived)), ('prep', prep), ('clf', clf)])


def tuned_pipeline(name, lot=LOT):
    model = joblib.load(lot / f'{name}.joblib')
    if name == 'SVM':  # les scores AP et ROC-AUC n'ont besoin que de l'ordre (decision_function)
        model.set_params(clf__probability=False)
    return clone(model)


def validation_scores(model, X):
    if hasattr(model, 'predict_proba') and getattr(model[-1], 'probability', True):
        return model.predict_proba(X)[:, list(model.classes_).index(1)]
    return model.decision_function(X)


def run(output, models=MODELS, n_jobs=4):
    train, val, features, _, _ = development_inputs()
    features = check_features(features)
    if not val.year.eq(2024).all():
        raise ValueError('La validation doit contenir uniquement 2024.')
    out = new_output(output)
    X, y = train[features], train.label
    folds = kfold_splits(train)
    rows, per_fold = [], []
    with threadpool_limits(limits=1):
        for name in models:
            reference = tuned_pipeline(name)
            splits = [(capped(f, y, CAPS.get(name)), c) for f, c in folds]
            for variant, pipe in ((REFERENCE, reference), (ENCODED, encoded_pipeline(reference, features))):
                start = perf_counter()
                cv = cross_validate(pipe, X, y, cv=splits, scoring=SCORING, n_jobs=n_jobs, error_score='raise')
                ix = capped(np.arange(len(y)), y, CAPS.get(name))
                model = clone(pipe).fit(X.iloc[ix], y.iloc[ix])
                score = validation_scores(model, val[features])
                n_inputs = len(features) + (0 if variant == REFERENCE else len(MONTHS) + 1)
                rows.append(dict(model=name, variant=variant, n_inputs=n_inputs,
                                 cv_average_precision_mean=float(np.mean(cv['test_average_precision'])),
                                 cv_average_precision_std=float(np.std(cv['test_average_precision'], ddof=1)),
                                 cv_roc_auc_mean=float(np.mean(cv['test_roc_auc'])),
                                 cv_roc_auc_std=float(np.std(cv['test_roc_auc'], ddof=1)),
                                 average_precision_2024=float(average_precision_score(val.label, score)),
                                 roc_auc_2024=float(roc_auc_score(val.label, score)),
                                 seconds=perf_counter() - start))
                per_fold += [dict(model=name, variant=variant, fold=i + 1, average_precision=a, roc_auc=r)
                             for i, (a, r) in enumerate(zip(cv['test_average_precision'], cv['test_roc_auc']))]
                print(name, variant, f"AP CV {rows[-1]['cv_average_precision_mean']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'ablation.csv', index=False)
    pd.DataFrame(per_fold).to_csv(out / 'ablation_plis.csv', index=False)
    write_json(out / 'manifest.json', dict(
        source=str(LOT.relative_to(LOT.parents[1])), models=list(models), derived=DERIVED,
        fwi_bounds=FWI_BOUNDS, fwi_classes=FWI_CLASSES, n_splits=len(folds), features=features,
        sklearn=sklearn.__version__, test_2025_loaded=False,
        note='Ablation descriptive : la décision gelée (SVM, seuil 0,20) reste inchangée.'))
    figure(table, out / 'ablation.png')
    return table


def figure(table, path):
    import matplotlib.pyplot as plt
    pivot = table.pivot(index='model', columns='variant', values='cv_average_precision_mean')
    error = table.pivot(index='model', columns='variant', values='cv_average_precision_std')
    order = [m for m in MODELS if m in pivot.index]
    ax = pivot.loc[order, [REFERENCE, ENCODED]].plot.bar(
        yerr=error.loc[order, [REFERENCE, ENCODED]], capsize=3, figsize=(8, 4), color=['#7765F5', '#FF654D'], rot=0)
    ax.set_ylabel('AP K-Fold (moyenne ± écart type)')
    ax.set_xlabel('')
    ax.set_title('Ablation de l’encodage explicite (5 plis groupés par année)')
    ax.legend(title=None, fontsize=8, loc='lower right')
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', required=True)
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()
    print(run(args.output, n_jobs=args.n_jobs).to_string())

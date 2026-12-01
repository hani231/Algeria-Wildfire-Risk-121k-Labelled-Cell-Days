"""Lot K-Fold : protocole, espaces de recherche, absence de fuite et reproductibilité."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from src.optimisation import (CAPS, LOT, MANDATORY, N_SPLITS, SCORING, _digest, best_threshold,
                              capped, check_features, default_pipeline, extended_metrics,
                              kfold_splits, positive_scores, search_space)
from src.siad03_extensions.data import FORBIDDEN
from src.siad03_extensions.evaluation import metrics

TUNABLE = [n for n in MANDATORY if n != 'Zero-R']


def _years_frame():
    rows = [dict(year=y, split='train', label=int(i % 4 == 0)) for y in range(2012, 2024) for i in range(40)]
    return pd.DataFrame(rows)


def test_kfold_has_five_disjoint_year_blocks():
    train = _years_frame()
    folds = kfold_splits(train)
    assert len(folds) == N_SPLITS == 5
    seen = []
    for fit, check in folds:
        assert not set(train.year.iloc[fit]) & set(train.year.iloc[check])
        assert len(set(fit) & set(check)) == 0
        seen.extend(check)
    assert sorted(seen) == list(range(len(train)))


@pytest.mark.parametrize('year,split', [(2024, 'val'), (2025, 'test'), (2024, 'train')])
def test_kfold_refuses_validation_or_test_rows(year, split):
    train = _years_frame()
    train.loc[0, ['year', 'split']] = [year, split]
    with pytest.raises(ValueError):
        kfold_splits(train)


@pytest.mark.parametrize('bad', sorted(FORBIDDEN | {'date', 'lat', 'lon', 'split'}))
def test_forbidden_predictors_rejected(bad):
    with pytest.raises(ValueError):
        check_features(['temp_max', bad])


def test_cap_only_subsamples_fit_rows_and_keeps_prevalence():
    y = pd.Series([1] * 300 + [0] * 700)
    ix = capped(np.arange(1000), y, 100)
    assert len(ix) == 100 and y.iloc[ix].mean() == pytest.approx(.3)
    assert np.array_equal(capped(np.arange(50), y, 100), np.arange(50))


@pytest.mark.parametrize('name', TUNABLE)
def test_every_tunable_model_has_a_real_search_space(name):
    _, space, kind, n_iter = search_space(name)
    size = len(ParameterGrid(space)) if kind == 'grid' else n_iter
    assert kind in ('grid', 'random') and size >= 18


def test_search_spaces_cover_course_notions():
    def values(name, key):
        _, space, *_ = search_space(name)
        space = space if isinstance(space, list) else [space]
        return [v for part in space for v in part.get(key, [])]
    assert set(values('SVM', 'clf__kernel')) == {'linear', 'rbf', 'poly'}
    assert len(set(values('SVM', 'clf__C'))) >= 4 and 0.01 in values('SVM', 'clf__gamma')
    assert set(values('DecisionTree', 'clf__criterion')) == {'gini', 'entropy'}
    assert max(values('DecisionTree', 'clf__ccp_alpha')) > 0
    assert set(values('K-NN', 'clf__p')) == {1, 2} and len(values('K-NN', 'clf__n_neighbors')) >= 6
    assert {type(s).__name__ for s in values('K-NN', 'transform')} == {'StandardScaler', 'MinMaxScaler', 'RobustScaler'}
    assert {type(c).__name__ for c in values('GaussianNB', 'clf')} == {'GaussianNB', 'CategoricalNB'}
    assert values('GaussianNB', 'clf__alpha') and values('GaussianNB', 'clf__var_smoothing')
    assert 'max_features' in str(search_space('Random Forest')[1])


@pytest.mark.parametrize('name', MANDATORY)
def test_preprocessing_is_inside_the_pipeline(name):
    for pipe in (default_pipeline(name), search_space(name)[0]):
        assert [s for s, _ in pipe.steps] == ['imputer', 'transform', 'clf']


def test_threshold_tie_prefers_fewer_alerts():
    y = np.array([0, 0, 1, 1])
    score = np.array([.1, .2, .8, .9])
    t, table = best_threshold(y, score, thresholds=(.3, .5, .7))
    assert t == .7 and table.f1.eq(1).all()


def test_extended_metrics_contains_course_metrics():
    m = extended_metrics([0, 1, 1, 0], [.2, .7, .4, .6], .5)
    for key in ('accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'f1_weighted', 'roc_auc', 'average_precision'):
        assert key in m
    assert m['f1_macro'] == pytest.approx(.5)


def test_scoring_includes_macro_and_weighted_f1():
    assert {'f1', 'f1_macro', 'f1_weighted', 'roc_auc', 'average_precision'} <= set(SCORING)


# ---- Lot publié -------------------------------------------------------------------------

published = pytest.mark.skipif(not (LOT / 'decision.json').is_file(), reason='lot K-Fold absent')


@published
def test_manifest_records_protocol_and_never_loads_2025():
    manifest = json.loads((LOT / 'manifest.json').read_text())
    assert manifest['n_splits'] >= 5 and manifest['test_2025_loaded'] is False
    assert manifest['caps'] == CAPS
    check_features(manifest['features'])
    folds = pd.read_csv(LOT / 'folds.csv')
    years = [int(y) for s in folds.years_check for y in s.split()]
    assert sorted(years) == list(range(2012, 2024))
    for name in MANDATORY:
        assert _digest(LOT / f'{name}.joblib') == manifest['models'][name]['sha256']
        cv = pd.read_csv(LOT / f'{name}_cv.csv')
        assert len(cv) == manifest['models'][name]['candidates']
        assert all(f'split{i}_test_average_precision' in cv for i in range(5))


@published
def test_decision_follows_the_declared_rule():
    decision = json.loads((LOT / 'decision.json').read_text())
    val = pd.read_csv(LOT / 'validation_2024.csv')
    tuned = val[(val.stage == 'optimisé') & (val.operating_point == '0.50')]
    assert decision['model'] == tuned.sort_values('average_precision', ascending=False).model.iloc[0]
    sweep = pd.read_csv(LOT / 'thresholds_2024.csv')
    part = sweep[sweep.model == decision['model']]
    assert decision['threshold'] == part.sort_values(['f1', 'threshold'], ascending=False).threshold.iloc[0]
    assert decision['refit'] is False


@published
def test_saved_metrics_match_saved_scores():
    preds = pd.read_csv(LOT / 'predictions_validation.csv')
    assert preds.year.eq(2024).all()
    manifest = json.loads((LOT / 'manifest.json').read_text())['models']
    val = pd.read_csv(LOT / 'validation_2024.csv')
    for name in MANDATORY:
        row = val[(val.model == name) & (val.stage == 'optimisé') & (val.operating_point != '0.50')].iloc[0]
        expected = metrics(preds.label, preds[name], manifest[name]['threshold_2024'])
        for key in ('tp', 'fp', 'fn', 'tn', 'f1', 'roc_auc', 'average_precision'):
            assert row[key] == pytest.approx(expected[key])


@published
@pytest.mark.parametrize('name', ['GaussianNB', 'DecisionTree', 'Zero-R'])
def test_serialized_pipeline_reproduces_validation_scores(name):
    from src.preprocessing import development_inputs
    _, val, features, _, _ = development_inputs()
    preds = pd.read_csv(LOT / 'predictions_validation.csv')
    score = positive_scores(joblib.load(LOT / f'{name}.joblib'), val[features])
    np.testing.assert_allclose(preds[name], score, rtol=1e-12, atol=1e-12)


TEST = LOT.parent / 'test_final_kfold'


@pytest.mark.skipif(not (TEST / 'result.json').is_file(), reason='test 2025 non ouvert')
def test_final_2025_matches_frozen_decision_and_predictions():
    import subprocess
    from src.siad03_extensions.data import ROOT
    decision = json.loads((LOT / 'decision.json').read_text())
    result = json.loads((TEST / 'result.json').read_text())
    preds = pd.read_csv(TEST / 'predictions.csv')
    assert preds.year.eq(2025).all() and len(preds) == 8467
    assert (result['model'], result['threshold']) == (decision['model'], decision['threshold'])
    for key, value in metrics(preds.label, preds[decision['model']], decision['threshold']).items():
        assert result[key] == pytest.approx(value)
    # Le gel est antérieur au premier commit contenant le résultat 2025.
    first = subprocess.run(['git', '-C', str(ROOT), 'log', '--diff-filter=A', '--format=%H', '--',
                            'results/test_final_kfold/result.json'], capture_output=True, text=True).stdout.split()
    known = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', result['freeze_commit'] + '^{commit}'])
    if first and known.returncode == 0:  # un clone superficiel (CI) n'a pas l'historique du gel
        ancestor = subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor',
                                   result['freeze_commit'], first[-1]])
        assert ancestor.returncode == 0 and result['freeze_commit'] != first[-1]

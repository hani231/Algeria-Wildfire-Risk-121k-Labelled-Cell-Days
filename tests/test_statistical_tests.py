"""Tests statistiques : formules, corrections et périmètre des données."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.siad03_extensions.data import ROOT
from src.statistical_tests import bh_adjust, cramers_v, kruskal_wallis, mann_whitney, mcnemar, rank_biserial, spearman

OUT = ROOT / 'results/statistical_tests'


def test_benjamini_hochberg_reference_values():
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(bh_adjust(p), [0.02, 0.04, 0.04, 0.02])
    with pytest.raises(ValueError):
        bh_adjust([0.2, 1.5])


def test_rank_biserial_extremes_and_scipy_agreement():
    a, b = np.array([5, 6, 7]), np.array([1, 2, 3, 4])
    u = stats.mannwhitneyu(a, b).statistic
    assert rank_biserial(u, 3, 4) == pytest.approx(1)
    assert rank_biserial(6, 3, 4) == pytest.approx(0)


def test_mann_whitney_sign_matches_direction():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({'label': [1] * 200 + [0] * 200,
                          'hot': np.r_[rng.normal(2, 1, 200), rng.normal(0, 1, 200)],
                          'noise': rng.normal(0, 1, 400)})
    table = mann_whitney(frame, ['hot', 'noise']).set_index('variable')
    assert table.loc['hot', 'rank_biserial'] > .5 and table.loc['hot', 'p_bh'] < 1e-6
    assert table.loc['noise', 'effect_size'] in ('négligeable', 'faible')


def test_cramers_v_bounds():
    assert cramers_v(pd.crosstab([0, 0, 1, 1] * 10, [0, 0, 1, 1] * 10)) == pytest.approx(1)
    assert cramers_v(pd.crosstab([0, 1, 0, 1] * 10, [0, 0, 1, 1] * 10)) == pytest.approx(0)


def test_kruskal_wallis_detects_seasonal_shift():
    rng = np.random.default_rng(1)
    months = np.repeat([6, 7, 8, 9, 10], 100)
    frame = pd.DataFrame({
        'date': pd.to_datetime({'year': 2020, 'month': months, 'day': 1}),
        'seasonal': months + rng.normal(0, .1, len(months)),
        'noise': rng.normal(0, 1, len(months)),
    })
    table = kruskal_wallis(frame, ['seasonal', 'noise']).set_index('variable')
    assert table.loc['seasonal', 'p_bh'] < 1e-6
    assert table.loc['seasonal', 'epsilon_squared'] > table.loc['noise', 'epsilon_squared']
    assert table.loc['seasonal', 'groups'] == 5


def test_mcnemar_counts_disagreements_only():
    y = np.array([1, 1, 0, 0, 1])
    n01, n10, p = mcnemar(y, [1, 1, 0, 1, 0], [1, 0, 1, 0, 0])
    assert (n01, n10) == (2, 1) and p == pytest.approx(1)


def test_spearman_redundancy_detection():
    x = np.arange(50.)
    frame = pd.DataFrame({'a': x, 'b': x ** 3, 'c': np.sin(x)})
    rho, pairs = spearman(frame, ['a', 'b', 'c'])
    assert rho.loc['a', 'b'] == pytest.approx(1)
    assert pairs[['variable_1', 'variable_2']].values.tolist() == [['a', 'b']]


@pytest.mark.skipif(not (OUT / 'data/method.json').is_file(), reason='tests non publiés')
def test_published_data_tests_use_train_only():
    method = json.loads((OUT / 'data/method.json').read_text())
    assert method['population'].startswith('train 2012') and method['n_train'] == 104979
    mw = pd.read_csv(OUT / 'data/mann_whitney.csv')
    assert len(mw) == 24 and (mw.n_fire + mw.n_no_fire).max() <= 104979
    chi = pd.read_csv(OUT / 'data/chi2.csv')
    assert (chi.min_expected > 5).all()
    kw = pd.read_csv(OUT / 'data/kruskal_wallis.csv')
    assert len(kw) == 24 and kw.p_bh.between(0, 1).all() and (kw.epsilon_squared >= 0).all()


@pytest.mark.skipif(not (OUT / 'models/friedman.json').is_file(), reason='tests non publiés')
def test_published_model_tests():
    fried = json.loads((OUT / 'models/friedman.json').read_text())
    assert fried['n_folds'] == 5 and fried['k_models'] == 6 and 0 <= fried['p_value'] <= 1
    mc = pd.read_csv(OUT / 'models/mcnemar_2024.csv')
    assert len(mc) == 5 and mc.p_bh.between(0, 1).all()

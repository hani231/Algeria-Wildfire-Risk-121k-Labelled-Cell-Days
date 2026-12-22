"""Erreurs et incertitude 2024 du lot K-Fold, qualité des variables du train."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analyse_2024_kfold import block_weights, run, weighted_scores
from src.preprocessing import development_inputs
from src.qualite_variables import quality_table
from src.siad03_extensions.data import ROOT

LOT = ROOT / 'results/analyse_2024_kfold'


def test_weighted_scores_match_scikit_learn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 300)
    score = rng.integers(0, 12, 300) / 12  # beaucoup d'ex æquo, comme les scores de l'arbre
    weights = rng.integers(0, 4, (5, 300))
    ap, auc = weighted_scores(label, score, weights)
    for i, w in enumerate(weights):
        assert ap[i] == pytest.approx(average_precision_score(label, score, sample_weight=w))
        assert auc[i] == pytest.approx(roc_auc_score(label, score, sample_weight=w))


def test_block_weights_keep_whole_blocks_together():
    blocks = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
    weights, n_blocks = block_weights(blocks, 50, seed=1)
    assert n_blocks == 3 and weights.shape == (50, 6)
    assert (weights[:, 0] == weights[:, 1]).all() and (weights[:, 3:] == weights[:, [3]]).all()
    assert (weights[:, 0] + weights[:, 2] + weights[:, 3] == n_blocks).all()


def test_published_analysis_is_reproduced(tmp_path):
    folder = run(tmp_path / 'analyse', replications=5)
    for name in ('erreurs_2024.csv', 'profils_erreurs.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(folder / name), pd.read_csv(LOT / name))
    point = ['modele', 'bloc', 'n_blocs', 'ap', 'roc_auc', 'ecart_ap']
    pd.testing.assert_frame_equal(pd.read_csv(folder / 'intervalles_2024.csv')[point],
                                  pd.read_csv(LOT / 'intervalles_2024.csv')[point])
    assert json.loads((LOT / 'manifest.json').read_text(encoding='utf-8'))['test_2025_loaded'] is False


def test_published_errors_and_intervals_agree_with_the_kfold_lot():
    published = pd.read_csv(ROOT / 'results/optimisation_kfold/validation_2024.csv')
    published = published[published.stage.eq('optimisé') & published.operating_point.eq('seuil F1 2024')].set_index('model')
    svm = published.loc['SVM', ['tp', 'fp', 'fn', 'tn']].astype(int).tolist()
    errors = pd.read_csv(LOT / 'erreurs_2024.csv')
    assert (errors.groupby('dimension')[['tp', 'fp', 'fn', 'tn']].sum() == svm).all(axis=None)
    spread = pd.read_csv(LOT / 'intervalles_2024.csv')
    assert (spread.ap_bas <= spread.ap).all() and (spread.ap <= spread.ap_haut).all()
    daily = spread[spread.bloc.eq('jour')].set_index('modele')
    for name, row in published.iterrows():
        assert daily.at[name, 'ap'] == pytest.approx(row.average_precision)
        assert daily.at[name, 'roc_auc'] == pytest.approx(row.roc_auc)


def test_quality_table_counts_missing_values_and_tukey_outliers():
    frame = pd.DataFrame({'pluie': [0.0] * 9 + [50.0], 'vent': [1.0, 2, 3, 4, 5, 6, 7, 8, 9, np.nan]})
    table = quality_table(frame, ['pluie', 'vent']).set_index('variable')
    assert table.at['pluie', 'part_extremes'] == .1 and table.at['vent', 'part_extremes'] == 0
    assert table.manquants.to_dict() == {'pluie': 0, 'vent': 1}


def test_published_quality_covers_the_24_variables_of_the_train():
    train, _, features, _, _ = development_inputs()
    published = pd.read_csv(ROOT / 'results/qualite_variables/variables_train.csv')
    assert sorted(published.variable) == sorted(features)
    pd.testing.assert_frame_equal(published, quality_table(train, features))

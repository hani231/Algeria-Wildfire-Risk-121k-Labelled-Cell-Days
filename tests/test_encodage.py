"""Encodage explicite (mois One-Hot, classe FWI ordinale) et ablation K-Fold publiée."""
import json

import numpy as np
import pandas as pd
import pytest

from src.encodage import (ENCODED, FWI_CLASSES, MODELS, REFERENCE, add_derived, encoded_pipeline, fwi_class,
                          month_from_doy, tuned_pipeline)
from src.optimisation import LOT
from src.preprocessing import development_inputs

PUBLISHED = LOT.parent / 'encodage_kfold'


def test_month_follows_non_leap_calendar():
    days = [1, 31, 32, 59, 60, 151, 152, 181, 182, 273, 274, 365]
    assert month_from_doy(days).tolist() == [1, 1, 2, 2, 3, 5, 6, 6, 7, 9, 10, 12]
    assert np.isnan(month_from_doy([np.nan])[0])


def test_fwi_classes_use_effis_bounds():
    values = [0, 5.19, 5.2, 11.19, 11.2, 21.3, 37.9, 38.0, 50.0, 80]
    expected = ['Très faible', 'Très faible', 'Faible', 'Faible', 'Modéré', 'Élevé', 'Élevé',
                'Très élevé', 'Extrême', 'Extrême']
    assert fwi_class(values).tolist() == expected
    assert pd.isna(fwi_class([np.nan])[0])


def test_derivation_is_stateless_and_uses_allowed_columns_only():
    frame = pd.DataFrame({'doy': [152, 200], 'fwi': [3.0, 45.0]})
    derived = add_derived(frame)
    assert derived.mois.tolist() == [6, 7]
    assert derived.classe_danger_fwi.tolist() == ['Très faible', 'Très élevé']
    assert list(frame.columns) == ['doy', 'fwi']


@pytest.mark.parametrize('name', ['GaussianNB', 'SVM'])
def test_encoded_pipeline_learns_inside_the_fit_rows(name):
    train, val, features, _, _ = development_inputs()
    sample = train.sample(1500, random_state=1)
    model = encoded_pipeline(tuned_pipeline(name), features).fit(sample[features], sample.label)
    matrix = np.asarray(model[:-1].transform(val[features].head(50)))
    assert matrix.shape == (50, len(features) + 12 + 1)
    np.testing.assert_allclose(matrix[:, len(features):len(features) + 12].sum(axis=1), 1)
    danger = model.named_steps['prep'].named_transformers_['danger']
    assert list(danger.steps[1][1].categories_[0]) == list(FWI_CLASSES)


@pytest.mark.skipif(not PUBLISHED.is_dir(), reason='ablation non publiée')
def test_published_ablation_reproduces_reference_and_never_opens_2025():
    manifest = json.loads((PUBLISHED / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['test_2025_loaded'] is False
    table = pd.read_csv(PUBLISHED / 'ablation.csv')
    assert set(table.model) == set(MODELS) and set(table.variant) == {REFERENCE, ENCODED}
    cv = pd.read_csv(LOT / 'cv_summary.csv').query("stage == 'optimisé'").set_index('model')
    reference = table[table.variant.eq(REFERENCE)].set_index('model')
    np.testing.assert_allclose(reference.cv_average_precision_mean,
                               cv.loc[reference.index, 'cv_average_precision_mean'], atol=1e-6)
    folds = pd.read_csv(PUBLISHED / 'ablation_plis.csv')
    assert folds.groupby(['model', 'variant']).fold.nunique().eq(5).all()

"""Contrats du benchmark complémentaire XGBoost et AdaBoost."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.boosting_benchmark import LOT, MODELS, candidates, preparation
from src.model_artifacts import load_pipeline, save_pipeline, sidecar
from src.siad03_extensions.data import load_development
from src.train_decision_tree import build_temporal_splits
from threadpoolctl import threadpool_limits


def synthetic():
    rng = np.random.default_rng(42)
    features = [f'mesure_{i}' for i in range(5)]
    train = pd.DataFrame(rng.normal(loc=0, scale=1, size=(200, 5)), columns=features)
    train.iloc[0, 0] = np.nan
    check = pd.DataFrame(rng.normal(loc=100, scale=1, size=(40, 5)), columns=features)
    frame = pd.concat([train, check], ignore_index=True)
    label = (frame.fillna(0).mesure_0 + rng.normal(scale=.5, size=len(frame)) > 0).astype(int)
    return train, check, label, features


@pytest.mark.parametrize('name', MODELS)
def test_pipeline_is_a_column_transformer_inside_the_fold(name):
    train, check, label, features = synthetic()
    estimator, grid = candidates(features)[name]
    assert isinstance(estimator, Pipeline)
    assert [step for step, _ in estimator.steps] == ['preparation', 'classifieur']
    preparation_step = estimator.named_steps['preparation']
    assert isinstance(preparation_step, ColumnTransformer)
    assert preparation_step.remainder == 'drop'
    assert [columns for _, _, columns in preparation_step.transformers] == [features]
    assert grid and all(key.startswith('classifieur__') for candidate in grid for key in candidate)
    model = clone(estimator).set_params(**{key: values[0] for key, values in grid[0].items()})
    model.fit(train, label[:len(train)])
    probabilities = model.predict_proba(check)
    assert probabilities.shape == (len(check), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_preparation_learns_statistics_on_the_fold_only():
    train, check, _, features = synthetic()
    fitted = preparation(features).fit(train)
    imputer = fitted.named_transformers_['mesures'].named_steps['imputer']
    column = features[0]
    assert imputer.statistics_[0] == pytest.approx(train[column].median())
    combined = pd.concat([train, check])[column].median()
    assert not np.isclose(imputer.statistics_[0], combined)


def test_the_five_folds_stay_chronological():
    frame = pd.DataFrame([(pd.Timestamp(year, 6, day), year, day % 2)
                          for year in range(2012, 2024) for day in range(1, 5)],
                         columns=['date', 'year', 'label'])
    folds = build_temporal_splits(frame, [2019, 2020, 2021, 2022, 2023])
    assert len(folds) == 5
    for fit, check in folds:
        assert frame.iloc[fit].date.max() < frame.iloc[check].date.min()
        assert not set(fit).intersection(check)


def test_xgboost_pipeline_is_saved_without_platform_specific_rng(tmp_path):
    train, check, label, features = synthetic()
    model = candidates(features)['XGBoost'][0]
    model.set_params(classifieur__n_estimators=10)
    model.fit(train, label[:len(train)])
    path = tmp_path / 'XGBoost.joblib'
    save_pipeline(model, path)
    assert sidecar(path).is_file()
    assert b'rng_state' not in path.read_bytes()
    reloaded = load_pipeline(path)
    np.testing.assert_allclose(reloaded.predict_proba(check), model.predict_proba(check),
                               rtol=0, atol=1e-12)


def test_published_batch_reproduces_the_validation_scores():
    _, val, features, _ = load_development()
    saved = pd.read_csv(LOT / 'predictions_validation.csv', parse_dates=['date'])
    keys = ['date', 'cell_id', 'year', 'label']
    pd.testing.assert_frame_equal(saved[keys], val[keys].reset_index(drop=True))
    assert saved.year.eq(2024).all() and len(saved) == len(val)
    summary = json.loads((LOT / 'search_summary.json').read_text())
    for name in MODELS:
        model = load_pipeline(LOT / f'{name}.joblib')
        assert list(model.feature_names_in_) == features
        assert all(model.get_params()[key] == value for key, value in summary[name]['best_params'].items())
        with threadpool_limits(limits=1):
            score = model.predict_proba(val[features])[:, list(model.classes_).index(1)]
        # XGBoost calcule en float32 : l'ordre des sommes peut décaler quelques scores
        # d'un ulp entre Linux et Windows. La tolérance reste bien inférieure à l'écart
        # qui révélerait un artefact différent.
        np.testing.assert_allclose(saved[name], score, atol=1e-6, rtol=1e-6)

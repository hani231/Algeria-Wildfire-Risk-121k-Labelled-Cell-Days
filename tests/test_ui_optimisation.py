"""Interface : vues K-Fold, tests statistiques et pipelines optimisés dans le studio."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.optimisation_page import available, confusion, kfold_pipelines
from src.ui.services import ROOT, _load_pipeline, training

needs_lot = pytest.mark.skipif(not available(), reason='lot K-Fold absent')


def test_confusion_layout():
    m = confusion([0, 0, 1, 1, 1], [.1, .8, .9, .2, .7], .5)
    assert m.values.tolist() == [[1, 1], [1, 2]]


@needs_lot
def test_model_arena_kfold_view_renders():
    app = AppTest.from_file(str(ROOT / 'src/app.py'), default_timeout=90).run()
    app.radio(key='page').set_value('Modèles').run()
    app.radio(key='arena_cohort').set_value('Optimisation K-Fold (K = 5)').run()
    assert not app.exception and not app.error
    app.selectbox(key='arena_kfold_model').set_value('K-NN').run()
    app.radio(key='arena_kfold_point').set_value('0.50').run()
    assert not app.exception and not app.error


def test_methodology_statistical_tab_renders():
    app = AppTest.from_file(str(ROOT / 'src/app.py'), default_timeout=90).run()
    app.radio(key='page').set_value('Méthodologie').run()
    assert not app.exception and not app.error
    assert any('Mann–Whitney' in m.value for m in app.markdown)


@needs_lot
def test_kfold_pipelines_predict_in_studio():
    tuned = kfold_pipelines()
    assert len(tuned) == 6
    app = AppTest.from_file(str(ROOT / 'src/app.py'), default_timeout=90).run()
    app.radio(key='page').set_value('Prédiction').run()
    for name in ('GaussianNB · K-Fold', 'DecisionTree · K-Fold'):
        path, threshold = tuned[name]
        app.selectbox(key='studio_model').set_value(name).run()
        assert not app.exception and not app.error
        (shown, used, inputs), label, _ = app.session_state['last_prediction']
        assert shown == name and used == threshold
        model = _load_pipeline(path, path.stat().st_mtime_ns)
        example = pd.DataFrame([dict(inputs)])[list(model.feature_names_in_)]
        expected = int(model.predict_proba(example)[0, 1] >= threshold)
        assert label == expected and app.metric[0].value.startswith(str(expected))


@needs_lot
def test_studio_defaults_to_frozen_kfold_decision():
    import json
    from src.optimisation import LOT
    frozen = json.loads((LOT / 'decision.json').read_text())['model'] + ' · K-Fold'
    app = AppTest.from_file(str(ROOT / 'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    assert app.selectbox(key='studio_model').value == frozen
    assert not app.exception and not app.error and app.metric


@needs_lot
def test_arena_shows_interpretation():
    if not (ROOT / 'results/interpretation/summary.json').is_file():
        pytest.skip('interprétation non publiée')
    app = AppTest.from_file(str(ROOT / 'src/app.py'), default_timeout=90).run()
    app.radio(key='page').set_value('Modèles').run()
    app.radio(key='arena_cohort').set_value('Optimisation K-Fold (K = 5)').run()
    assert not app.exception and not app.error
    assert any('SI fwi' in block.value for block in app.code)

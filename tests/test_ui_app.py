import json

from streamlit.testing.v1 import AppTest

from src.ui.model_pages import studio_pipelines
from src.ui.services import ROOT, SCENARIOS, _load_pipeline, artifact_stamp, input_summary, scenarios, training


def _features():
    return json.loads((ROOT/'config/protocole.json').read_text())['features']


def expected_class(path, threshold):
    model = _load_pipeline(path, artifact_stamp(path))
    example = input_summary(tuple(model.feature_names_in_)).initial.to_frame().T
    return int(model.predict_proba(example)[0, 1] >= threshold)


def test_navigation_and_instant_prediction():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    assert not app.exception and not app.error
    for page in ('Exploration', 'Carte', 'Modèles', 'Méthodologie', 'Découvertes', 'Équipe', 'Prédiction'):
        app.radio(key='page').set_value(page).run()
        assert not app.exception and not app.error, page
    # Sans clic : le résultat du pipeline gelé s'affiche dès l'ouverture du studio.
    name, (path, threshold, _) = next(iter(studio_pipelines().items()))
    assert app.selectbox(key='studio_model').value == name
    assert app.metric[0].value.startswith(str(expected_class(path, threshold)))


def test_no_predictor(monkeypatch):
    monkeypatch.setattr('src.ui.model_pages.ARTIFACTS', {})
    monkeypatch.setattr('src.ui.model_pages.kfold_pipelines', lambda: {})
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    assert 'Aucun pipeline' in app.warning[0].value


def test_map_empty_months():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Carte').run()
    app.multiselect(key='map_months').set_value([]).run()
    assert not app.exception
    assert 'Aucune observation' in app.info[0].value


def test_curves_use_matching_validation_scores():
    import numpy as np
    from sklearn.metrics import auc
    from src.ui.services import comparison
    from src.ui.curves import curve_points
    for name, row in comparison().iterrows():
        roc, pr = curve_points(name)
        assert np.isclose(auc(roc.iloc[:, 0], roc.iloc[:, 1]), row.roc_auc)
        assert np.isclose(-np.sum(np.diff(pr.Rappel) * pr.Précision.iloc[:-1]), row.average_precision)


def test_all_deployed_pipelines_in_studio():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    app.checkbox(key='studio_history').check().run()
    options = studio_pipelines(history=True)
    assert len(options) == 16
    for name, (path, threshold, _) in options.items():
        app.selectbox(key='studio_model').set_value(name).run()
        assert not app.exception and not app.error, name
        assert app.metric[0].value.startswith(str(expected_class(path, threshold))), name


def test_history_is_optional_and_frozen_pipeline_comes_first():
    default = list(studio_pipelines())
    frozen = json.loads((ROOT/'results/optimisation_kfold/decision.json').read_text())['model']
    assert default[0] == f'{frozen} · K-Fold'
    assert sum(name.endswith(' · K-Fold') for name in default) == 6
    assert set(default) - {n for n in default if n.endswith(' · K-Fold')} == {'XGBoost', 'AdaBoost'}


def test_scientific_insights_preserves_monthly_pairing():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Méthodologie').run()
    assert 'Analyses appariées' in [tab.label for tab in app.tabs]
    next(item for item in app.radio if item.label == 'Appariement').set_value('sensibilite_mois').run()
    assert not app.exception and not app.error
    assert any('p ajustée' in item.value for item in app.caption)


def test_frozen_threshold_visible_in_studio():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    assert any('0.20' in item.value and '0,50' in item.value for item in app.caption)


def test_studio_retains_inputs_and_updates_instantly():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    app.slider(key='studio_input_doy').set_value(200).run()
    result, probability = app.metric[0].value, app.metric[1].value
    app.radio(key='page').set_value('Accueil').run()
    app.radio(key='page').set_value('Prédiction').run()
    assert app.slider(key='studio_input_doy').value == 200
    assert (app.metric[0].value, app.metric[1].value) == (result, probability)
    app.slider(key='studio_input_doy').set_value(240).run()
    assert not app.exception and not app.error
    assert app.metric[1].value != probability


def test_scenarios_fill_real_training_observations():
    features = tuple(_features())
    data = training()
    for choice, row in scenarios(features).items():
        assert (data.loc[row.name, list(features)] == row).all(), choice
    assert data.loc[scenarios(features)[SCENARIOS[1]].name, 'label'] == 1
    assert data.loc[scenarios(features)[SCENARIOS[2]].name, 'label'] == 0
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Prédiction').run()
    for choice in SCENARIOS:
        app.radio(key='studio_scenario').set_value(choice).run()
        assert not app.exception and not app.error, choice
        assert app.slider(key='studio_input_temp_mean').value == float(scenarios(features)[choice]['temp_mean'])
        assert app.metric


def test_comparison_and_sensitivity_panels():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=90).run()
    app.radio(key='page').set_value('Prédiction').run()
    app.toggle(key='studio_compare').set_value(True).run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value
    assert len(table) == 6 and table['Probabilité classe 1'].between(0, 1).all()
    app.toggle(key='studio_sensitivity').set_value(True).run()
    app.selectbox(key='studio_sensitivity_var').set_value('temp_max').run()
    assert not app.exception and not app.error


def test_test_cohort_displays_published_metrics_without_inference(monkeypatch):
    published = json.loads((ROOT/'results/test_final_kfold/result.json').read_text())
    frozen = json.loads((ROOT/'results/optimisation_kfold/decision.json').read_text())
    assert (published['model'], published['threshold']) == (frozen['model'], frozen['threshold'])
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Modèles').run()

    def unexpected(*args, **kwargs):
        raise AssertionError('Le panneau de lecture ne charge aucun estimateur')
    monkeypatch.setattr('src.ui.model_pages.pipeline', unexpected)
    monkeypatch.setattr('src.ui.model_pages._load_pipeline', unexpected)
    app.radio(key='arena_cohort').set_value('Test final 2025').run()
    assert not app.exception and not app.error
    assert [item.value for item in app.metric] == [
        f'{published[key]:.3f}' for key in ('precision', 'recall', 'f1')]
    assert not app.selectbox


def test_alert_view_uses_published_validation_counts():
    import pandas as pd
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Modèles').run()
    app.radio(key='arena_cohort').set_value('Alertes du modèle retenu (2024)').run()
    assert not app.exception
    table = app.dataframe[0].value
    source = pd.read_csv(ROOT/'results/alertes_2024_kfold/thresholds.csv')
    assert table['Fausses alertes'].tolist() == source.fp.tolist()
    assert table['Détections retrouvées'].tolist() == source.tp.tolist()


def test_arena_opens_on_kfold_and_keeps_extended_comparison():
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=60).run()
    app.radio(key='page').set_value('Modèles').run()
    assert app.radio(key='arena_cohort').value == 'Optimisation K-Fold (K = 5)'
    app.radio(key='arena_cohort').set_value('Comparaison élargie (seuil 0,50)').run()
    assert not app.exception and not app.error
    app.selectbox(key='arena_extended_model').set_value('XGBoost').run()
    assert not app.exception and not app.error

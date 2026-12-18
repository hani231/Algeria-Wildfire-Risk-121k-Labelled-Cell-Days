from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import numpy as np
from scipy import stats

from src.eda_view import descriptive_statistics, filter_training, modality_frequencies

ROOT = Path(__file__).resolve().parents[1]


def test_filters_never_include_future(small_data):
    filtered = filter_training(small_data, (2012, 2025), [1], months=[6], cells=['a'])
    assert len(filtered) == 2
    assert set(filtered.year) == {2012, 2013}
    assert set(filtered.label) == {1}
    assert set(filtered.cell_id) == {'a'}
    assert filter_training(small_data, (2012, 2023), []).empty
    assert filter_training(small_data, (2012, 2023), [0, 1], months=[]).empty


def test_real_dashboard_filters_and_empty_result():
    app = AppTest.from_file(str(ROOT / 'src/run_eda_demo.py'), default_timeout=60).run()
    assert len(app.exception) == 0
    assert app.metric[0].value == '104,979'
    assert len(app.dataframe) == 3
    assert [tab.label for tab in app.tabs] == [
        'Vue d’ensemble', 'Distributions', 'Relations entre variables'
    ]
    assert len(app.subheader) == 6
    assert 'Fréquences et part des détections par modalité' in [s.value for s in app.subheader]
    stats_table = app.dataframe[0].value
    assert {'médiane', 'IQR', 'asymétrie', 'aplatissement', 'coef. de variation'} <= set(stats_table.columns)
    app.selectbox(key='eda_modality').set_value('Classe de danger FWI').run()
    assert len(app.exception) == 0
    app.slider(key='eda_years').set_range(2020, 2023).run()
    assert len(app.exception) == 0
    assert int(app.metric[0].value.replace(',', '')) < 104979
    app.multiselect(key='eda_labels').set_value([]).run()
    assert len(app.exception) == 0
    assert any('Aucune observation' in x.value for x in app.info)


def test_constant_and_missing_variable_dashboard():
    code = '''
import pandas as pd
from src.eda_view import render_eda
df = pd.DataFrame(dict(split=['train']*3, year=[2012]*3,
date=['2012-06-01','2012-06-02','2012-06-03'], label=[0,0,0],
cell_id=['a']*3, temp_max=[30.,30.,30.], ndvi=[float('nan')]*3))
render_eda(df)
'''
    app = AppTest.from_string(code, default_timeout=30).run()
    assert not app.exception
    app.selectbox(key='eda_variable').set_value('ndvi').run()
    assert not app.exception
    assert any('entièrement manquante' in x.value for x in app.info)
    app.multiselect(key='eda_months').set_value([]).run()
    assert not app.exception
    assert any('Aucune observation' in x.value for x in app.info)


def test_sparse_pair_does_not_display_perfect_correlation():
    code = """
import pandas as pd
from src.eda_view import render_eda
df = pd.DataFrame(dict(split=['train']*4, year=[2012]*4, date=['2012-06-01']*4,
                       label=[0,0,1,1], cell_id=['a','b','c','d'],
                       temp_max=[10,20,30,None], rh_mean=[None,30,40,50]))
render_eda(df)
"""
    app = AppTest.from_string(code).run()
    assert not app.exception
    assert any('Aucune paire de variables distinctes' in item.value for item in app.info)


def test_descriptive_statistics_on_known_values():
    x = [1.0, 2.0, 3.0, 4.0, 10.0]
    frame = pd.DataFrame({'a': x + [np.nan], 'b': [0.0, 0.0, 1.0, -1.0, 0.0, 0.0]})
    table = descriptive_statistics(frame, ['a', 'b'])
    row = table.loc['a']
    assert row['effectif'] == 5 and row['médiane'] == 3.0
    assert row['Q1'] == 2.0 and row['Q3'] == 4.0 and row['IQR'] == 2.0
    assert np.isclose(row['asymétrie'], stats.skew(x, bias=False))
    assert np.isclose(row['aplatissement'], stats.kurtosis(x, fisher=True, bias=False))
    assert np.isclose(row['coef. de variation'], np.std(x, ddof=1) / 4.0)
    assert row['asymétrie'] > 0           # queue à droite (valeur 10)
    assert np.isnan(table.loc['b', 'coef. de variation'])  # moyenne nulle : non défini


def test_modality_frequencies_share_of_label_one():
    frame = pd.DataFrame(dict(
        date=['2012-06-01', '2012-06-02', '2012-07-01', '2013-07-02', '2013-08-01'],
        year=[2012, 2012, 2012, 2013, 2013], label=[1, 0, 1, 1, 0],
        fwi=[2.0, 60.0, 60.0, 15.0, np.nan]))
    months = modality_frequencies(frame, 'Mois')
    assert list(months.index) == ['juin (6)', 'juillet (7)', 'août (8)']
    assert months['observations'].tolist() == [2, 2, 1]
    assert months['part label = 1'].tolist() == [0.5, 1.0, 0.0]
    assert np.isclose(months['part des observations'].sum(), 1.0)
    years = modality_frequencies(frame, 'Année')
    assert years.loc[2012, 'part label = 1'] == 2 / 3 and years.loc[2013, 'avec détection'] == 1
    danger = modality_frequencies(frame, 'Classe de danger FWI')
    assert list(danger.index) == ['Très faible', 'Modéré', 'Extrême']   # ordre EFFIS, FWI manquant exclu
    assert danger.loc['Extrême', 'observations'] == 2 and danger.loc['Extrême', 'part label = 1'] == 0.5
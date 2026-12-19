"""Garde-fou du protocole sur les sources de modélisation, y compris les lots d'IASD12 et d'IASD17.

Échoue si un notebook ou un script de modélisation cite une variable interdite ou sélectionne 2025.
L'évaluation finale autorisée (src/final_evaluation_kfold.py, src/final_evaluation.py) n'est pas analysée ici :
elle a ses propres garde-fous (décision gelée et empreintes vérifiées).
"""
import json
import re

import nbformat
import pytest

from src.siad03_extensions.data import ROOT

FORBIDDEN = ('ndvi_normal', 'ndvi_anomaly', 'days_since_last_fire', 'n_detections', 'max_frp', 'sample_kind')
NOTEBOOKS = ['02_preprocessing_encoding', '03_model_training_evaluation', '03_zeror_naive_bayes', '04_knn', 'acp']
SCRIPTS = ['src/knn_acp_kfold.py', 'src/boosting_kfold.py', 'src/boosting_benchmark.py', 'src/encodage.py']
# Le notebook 02 montre volontairement que ces colonnes reproduisent la cible (section « Fuite de cible »).
LEAK_DEMO = {'02_preprocessing_encoding'}
TOUCH_2025 = re.compile(r"""(==|\.eq\(|isin\(\[?)\s*(2025|['"]test['"])|year\s*>=?\s*202[45]|['"]split['"]\]\s*==\s*['"]test""")
QUOTED = re.compile(r"""['"](%s)['"]""" % '|'.join(FORBIDDEN))


def code_of(name):
    if name.endswith('.py'):
        return (ROOT / name).read_text(encoding='utf-8')
    nb = nbformat.read(ROOT / 'notebooks' / f'{name}.ipynb', as_version=4)
    return '\n'.join(c.source for c in nb.cells if c.cell_type == 'code')


@pytest.mark.parametrize('name', NOTEBOOKS + SCRIPTS)
def test_no_forbidden_variable_in_modelling_sources(name):
    if name in LEAK_DEMO:
        pytest.skip('démonstration explicite de la fuite, refusée ensuite par check_features')
    # Une assertion d'exclusion (« assert not set(FEATURES) & {...} ») cite ces noms pour les refuser.
    code = '\n'.join(line for line in code_of(name).splitlines() if not line.lstrip().startswith('assert'))
    found = QUOTED.findall(code)
    assert not found, f'{name} cite des variables interdites : {sorted(set(found))}'


@pytest.mark.parametrize('name', NOTEBOOKS + SCRIPTS)
def test_modelling_sources_never_select_2025(name):
    found = TOUCH_2025.findall(code_of(name))
    assert not found, f'{name} sélectionne 2025 ou la partition test : {found}'


@pytest.mark.parametrize('lot', ['knn_acp_kfold', 'boosting_kfold'])
def test_new_lots_use_the_24_protocol_variables_and_never_2025(lot):
    protocol = json.loads((ROOT / 'config/protocole.json').read_text(encoding='utf-8'))['features']
    manifest = json.loads((ROOT / 'results' / lot / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['features'] == protocol and len(protocol) == 24
    assert manifest['test_2025_loaded'] is False
    assert 'StratifiedGroupKFold' in manifest['cv'] and manifest['selection'].startswith('Average Precision')


def test_guard_detects_the_original_iasd12_violations():
    """Le garde-fou aurait signalé la version d'origine des notebooks d'IASD12 (commit 39531eb)."""
    original = "features = ['fwi', 'ndvi_normal']\ntest_df = df[df['split'] == 'test'].copy()"
    assert QUOTED.findall(original) == ['ndvi_normal']
    assert TOUCH_2025.findall(original)

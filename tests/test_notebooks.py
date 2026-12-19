"""Notebooks du parcours imposé : exécutés, sans erreur et sans lecture interdite."""
import nbformat
import pytest

from src.siad03_extensions.data import ROOT

# 04_knn et acp : lot d'IASD12 corrigé (24 variables, K-Fold sur le train, 2025 jamais chargé).
NOTEBOOKS = ['01_eda_and_cleaning', '02_preprocessing_encoding', '03_model_training_evaluation', '04_knn', 'acp']


@pytest.mark.parametrize('name', NOTEBOOKS)
def test_notebook_executed_without_error(name):
    nb = nbformat.read(ROOT / 'notebooks' / f'{name}.ipynb', as_version=4)
    code = [c for c in nb.cells if c.cell_type == 'code']
    assert code and all(c.execution_count for c in code), 'cellule non exécutée'
    assert not [o for c in code for o in c.outputs if o.output_type == 'error']
    assert sum(c.cell_type == 'markdown' for c in nb.cells) >= 5


@pytest.mark.parametrize('name', NOTEBOOKS[1:])
def test_modelling_notebooks_never_fit_on_2025(name):
    source = '\n'.join(c.source for c in nbformat.read(ROOT / 'notebooks' / f'{name}.ipynb', 4).cells)
    assert "split.eq('test')" not in source and 'year == 2025' not in source
    assert '.fit(' not in source.replace("search_space('K-NN')[0].fit(train.iloc[fit]", '')

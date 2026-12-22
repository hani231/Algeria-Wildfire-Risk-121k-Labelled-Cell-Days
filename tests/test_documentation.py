"""Le rapport, le README et les guides disent la même chose que les résultats publiés."""
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest

from src.build_report import SAMPLE_STD, decimal, interval, published_tables
from src.siad03_extensions.data import ROOT

REPORT = (ROOT / 'docs/Rapport_MiniProject.md').read_text(encoding='utf-8')
README = (ROOT / 'README.md').read_text(encoding='utf-8')


def spread(model, block='jour'):
    table = pd.read_csv(ROOT / 'results/analyse_2024_kfold/intervalles_2024.csv')
    row = table[table.modele.eq(model) & table.bloc.eq(block)].iloc[0]
    return row, interval(row.ecart_bas, row.ecart_haut)


def test_relative_links_of_the_documentation_exist():
    files = [ROOT / 'README.md', ROOT / 'data/raw/README.md', *(ROOT / 'docs').glob('*.md'), *(ROOT / 'notebooks').glob('*.md')]
    broken = []
    for file in files:
        # Le rapport est assemblé depuis la racine : ses images partent de là.
        base = ROOT if file.name == 'Rapport_MiniProject.md' else file.parent
        for target in re.findall(r'\]\(([^)\s]+)\)', file.read_text(encoding='utf-8')):
            if not re.match(r'(https?:|mailto:|#)', target) and not Path(base, unquote(target.split('#')[0])).exists():
                broken.append(f'{file.name} : {target}')
    assert not broken, broken


def test_report_uses_every_computed_table_once_with_a_caption():
    slots = re.findall(r'\{\{(\w+)\|([^{}]+)\}\}', REPORT)
    assert sorted(key for key, _ in slots) == sorted(published_tables())
    assert len(re.findall(r'\{\{', REPORT)) == len(slots)


def test_report_citations_match_the_reference_list():
    listed = [int(n) for n in re.findall(r'\[\]\{#ref-(\d+)\}', REPORT)]
    cited = {int(n) for n in re.findall(r'\]\(#ref-(\d+)\)', REPORT)}
    assert listed == list(range(1, len(listed) + 1)) and cited == set(listed)


def test_uncertainty_quoted_in_the_report_matches_the_published_intervals():
    for model in ('SVM (première étude)', 'GaussianNB (première étude)'):
        row, bounds = spread(model)
        assert f'{decimal(row.ecart_ap, sign=True)} {bounds}' in REPORT
    assert spread('DecisionTree', 'semaine')[1] in REPORT
    for model in ('Random Forest', 'K-NN', 'GaussianNB'):  # « l'intervalle contient zéro »
        row, _ = spread(model)
        assert row.ecart_bas < 0 < row.ecart_haut


@pytest.mark.parametrize('text', [REPORT, README], ids=['rapport', 'README'])
def test_final_result_and_both_openings_of_2025_are_stated(text):
    result = json.loads((ROOT / 'results/test_final_kfold/result.json').read_text(encoding='utf-8'))
    first = json.loads((ROOT / 'results/test_final/result.json').read_text(encoding='utf-8'))
    plain = text.replace('\u202f', ' ').replace('\xa0', ' ')
    for value in (result['tp'], result['positives'], result['fp'], first['fp']):
        assert f'{value:,}'.replace(',', ' ') in plain
    for key in ('precision', 'recall', 'f1', 'roc_auc', 'average_precision'):
        assert decimal(result[key]) in plain and decimal(first[key]) in plain
    assert 'Deux décisions, deux ouvertures de 2025' in plain
    assert not re.search(r'(ouvert|évalué|mesuré)e? une (seule )?fois', plain)


def test_readme_boosting_rows_match_the_kfold_lot():
    for row in pd.read_csv(ROOT / 'results/boosting_kfold/validation_2024.csv').itertuples():
        line = next(line for line in README.splitlines() if line.startswith(f'| {row.model} (complément)'))
        for value in (f'{decimal(row.ap_cv)} ± {decimal(row.ap_cv_std * SAMPLE_STD)}', decimal(row.roc_auc_cv),
                      decimal(row.average_precision_2024), f'{decimal(row.f1_2024)} ({decimal(row.seuil_f1_2024, 2)})'):
            assert value in line

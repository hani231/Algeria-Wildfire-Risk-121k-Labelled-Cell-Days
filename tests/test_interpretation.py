"""Interprétation postérieure au gel : règles lisibles et importances publiées."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.interpretation import rules_text
from src.siad03_extensions.data import ROOT

OUT = ROOT / 'results/interpretation'


def test_rules_report_real_leaf_rates():
    X = pd.DataFrame({'fwi': [1., 2., 3., 10., 11., 12.]})
    y = pd.Series([0, 0, 0, 1, 1, 0])
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    text = rules_text(tree, ['fwi'], X, y)
    lines = text.strip().splitlines()
    assert len(lines) == 2 and all(line.startswith('SI fwi') for line in lines)
    assert 'fwi <= 6.5' in text and '0.0%' in text and '66.7%' in text and '(n = 3)' in text


@pytest.mark.skipif(not (OUT / 'summary.json').is_file(), reason='interprétation non publiée')
def test_published_interpretation_is_complete():
    summary = json.loads((OUT / 'summary.json').read_text())
    assert summary['cohort'] == 'validation 2024' and summary['decision_model'] == 'SVM'
    svm = pd.read_csv(OUT / 'permutation_SVM.csv')
    assert len(svm) == 24 and np.isfinite(svm.ap_drop_mean).all()
    assert len((OUT / 'arbre_profondeur3.txt').read_text().splitlines()) == summary['tree']['leaves']

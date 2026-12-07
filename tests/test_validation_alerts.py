import json

import pandas as pd
import pytest

from src.models import CONFIG, LOT
from src.validation_alerts import KFOLD_LOT, published_alerts, summarize_alerts


@pytest.mark.parametrize('lot', [LOT, KFOLD_LOT], ids=['premier-benchmark', 'kfold'])
def test_published_thresholds_counts_and_reliability(lot):
    tables = published_alerts(lot)
    thresholds = tables['thresholds'].set_index('threshold')
    frozen = json.loads((lot / 'decision.json').read_text())
    published = pd.read_csv(lot / 'thresholds_2024.csv')
    model = published[published.model.eq(frozen['model'])]
    assert not model.empty
    shared = model[model.threshold.isin(thresholds.index)]
    assert frozen['threshold'] in shared.threshold.values
    for row in shared.itertuples():
        assert thresholds.loc[row.threshold, 'f1'] == pytest.approx(row.f1)
    assert thresholds.index.tolist() == json.loads(CONFIG.read_text())['thresholds']
    assert thresholds.fp.is_monotonic_decreasing and thresholds.fn.is_monotonic_increasing
    counts = ['tp', 'fn', 'fp', 'tn']
    expected = thresholds.loc[frozen['threshold']]
    assert expected[counts].sum() == expected.n == 8423
    assert tables['months'][counts].sum().tolist() == expected[counts].tolist()
    bins = tables['reliability']
    assert bins.n.sum() == expected.n
    assert (bins.n * bins.observed).sum() == pytest.approx(expected.positives)


@pytest.mark.parametrize('column', ['year', 'date'])
def test_rejects_mixed_cohort(column):
    scores = pd.read_csv(LOT / 'predictions_validation.csv', nrows=2)
    scores.loc[0, column] = 2025 if column == 'year' else '2025-06-01'
    with pytest.raises(ValueError, match='2024'):
        summarize_alerts(scores, 'SVM', .2, [.2])


def test_kfold_alert_tables_match_published_folder():
    fresh = published_alerts(KFOLD_LOT)
    folder = LOT.parent / 'alertes_2024_kfold'
    for name, table in fresh.items():
        stored = pd.read_csv(folder / f'{name}.csv')
        fresh_table = table.reset_index(drop=True).astype({c: str for c in table.select_dtypes('category')})
        pd.testing.assert_frame_equal(fresh_table, stored, check_dtype=False, atol=1e-9)

"""Erreurs et incertitude du lot K-Fold sur la validation 2024, à partir des scores déjà publiés.

Aucun modèle n'est réajusté, aucune décision n'est modifiée et 2025 n'est jamais chargé. Trois sorties :

- `erreurs_2024.csv` : VP, FP, FN et VN du modèle retenu par quartile de mesure (bornes apprises sur le
  train) et par bloc d'un degré ;
- `profils_erreurs.csv` : médianes des mesures selon le type de décision ;
- `intervalles_2024.csv` : intervalles à 95 % de l'AP et de la ROC-AUC, et écart d'AP apparié avec le
  modèle retenu, par bootstrap de blocs (journées ou semaines entières, car deux cellules voisines
  observées le même jour partagent la même météo).

    python -m src.analyse_2024_kfold --output results/local_runs/analyse_2024   # moins d'une minute
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.development_profiles import align_scores, error_profiles
from src.models import LOT
from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output, write_json
from src.validation_alerts import KFOLD_LOT

SEED, REPLICATIONS = 42, 2000
PROFILE = ['temp_max', 'rh_mean', 'fwi']
FIRST_STUDY = ['SVM', 'GaussianNB']  # les deux AP 2024 les plus élevées de la première étude


def weighted_scores(label, score, weights):
    """AP et ROC-AUC de chaque ligne de `weights` (réplications × observations), ex æquo compris."""
    order = np.argsort(-score, kind='stable')
    y, s, w = label[order], score[order], weights[:, order].astype(float)
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # dernière position de chaque groupe d'ex æquo
    tp = np.cumsum(w * y, axis=1)[:, ends]
    fp = np.cumsum(w * (1 - y), axis=1)[:, ends]
    step_tp, step_fp = np.diff(tp, prepend=0.0), np.diff(fp, prepend=0.0)
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
    positives, negatives = tp[:, -1], fp[:, -1]
    ap = (step_tp * precision).sum(axis=1) / positives
    auc = (step_fp * (tp - step_tp / 2)).sum(axis=1) / (positives * negatives)
    return ap, auc


def block_weights(blocks, replications, seed):
    """Nombre de tirages de chaque observation quand des blocs entiers sont rééchantillonnés avec remise."""
    codes, names = pd.factorize(blocks)
    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)),
                                                    size=replications)
    return draws[:, codes], len(names)


def intervals(frame, models, reference, replications=REPLICATIONS, seed=SEED):
    label = frame.label.to_numpy()
    calendar = frame.date.dt.isocalendar()
    units = {'jour': frame.date, 'semaine': calendar.year.astype(str) + '-' + calendar.week.astype(str)}
    point = {m: weighted_scores(label, frame[m].to_numpy(), np.ones((1, len(frame)))) for m in models}
    rows = []
    for unit, blocks in units.items():
        weights, n_blocks = block_weights(blocks, replications, seed)
        draws = {m: weighted_scores(label, frame[m].to_numpy(), weights) for m in models}
        for model in models:
            ap, auc = draws[model]
            gap = ap - draws[reference][0]
            rows.append({'modele': model, 'bloc': unit, 'n_blocs': n_blocks,
                         'ap': point[model][0][0], 'ap_bas': np.quantile(ap, .025), 'ap_haut': np.quantile(ap, .975),
                         'roc_auc': point[model][1][0], 'roc_bas': np.quantile(auc, .025),
                         'roc_haut': np.quantile(auc, .975),
                         'ecart_ap': point[model][0][0] - point[reference][0][0],
                         'ecart_bas': np.quantile(gap, .025), 'ecart_haut': np.quantile(gap, .975)})
    return pd.DataFrame(rows)


def decision_profiles(linked, model, threshold):
    alert, positive = linked[model].ge(threshold), linked.label.eq(1)
    kind = pd.Series(np.select([positive & alert, ~positive & alert, positive & ~alert], ['VP', 'FP', 'FN'], 'VN'),
                     index=linked.index, name='decision')
    table = linked.groupby(kind)[PROFILE].median()
    table.insert(0, 'n', kind.value_counts())
    return table.reindex(['VP', 'FP', 'FN', 'VN'])


def run(output, replications=REPLICATIONS):
    train, val, _, _, _ = development_inputs()
    decision = json.loads((KFOLD_LOT / 'decision.json').read_text(encoding='utf-8'))
    model, threshold = decision['model'], decision['threshold']
    scores = pd.read_csv(KFOLD_LOT / 'predictions_validation.csv', parse_dates=['date'])
    first = pd.read_csv(LOT / 'predictions_validation.csv', parse_dates=['date'])
    linked = align_scores(val, scores, model)
    models = [c for c in scores.columns if c not in ('date', 'cell_id', 'year', 'label')]
    renamed = {m: f'{m} (première étude)' for m in FIRST_STUDY}
    both = scores.merge(first[['date', 'cell_id', *FIRST_STUDY]].rename(columns=renamed),
                        on=['date', 'cell_id'], validate='one_to_one')
    if len(both) != len(val):
        raise ValueError('Les scores des deux lots ne décrivent pas les mêmes cellules-jours de 2024.')
    folder = new_output(output)
    error_profiles(train, linked, model, threshold).to_csv(folder / 'erreurs_2024.csv', index=False)
    decision_profiles(linked, model, threshold).to_csv(folder / 'profils_erreurs.csv')
    intervals(both, [*models, *renamed.values()], model, replications).to_csv(
        folder / 'intervalles_2024.csv', index=False)
    write_json(folder / 'manifest.json', dict(
        source='results/optimisation_kfold/predictions_validation.csv et results/benchmark_final/predictions_validation.csv',
        model=model, threshold=threshold, replications=replications, seed=SEED,
        blocs='journées puis semaines ISO entières, tirées avec remise', test_2025_loaded=False,
        note='Analyse descriptive : la décision gelée reste inchangée.'))
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replications', type=int, default=REPLICATIONS)
    args = parser.parse_args()
    print(run(args.output, args.replications))

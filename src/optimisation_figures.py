"""Figures du lot K-Fold à partir des CSV publiés (aucun réajustement)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

from src.optimisation import LOT, MANDATORY  # noqa: E402
from src.siad03_extensions.data import ROOT  # noqa: E402

FIGURES = ROOT / 'figures/optimisation'
STATS = ROOT / 'results/statistical_tests'
COLORS = dict(zip(MANDATORY, ['#8c8c8c', '#4c78a8', '#59a14f', '#2f6b2a', '#b07aa1', '#e15759']))


def roc_pr(lot=LOT, out=FIGURES, file='predictions_validation.csv', suffix='2024'):
    data = pd.read_csv(lot / file)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for name in MANDATORY:
        if name not in data:
            continue
        fpr, tpr, _ = roc_curve(data.label, data[name])
        p, r, _ = precision_recall_curve(data.label, data[name])
        from sklearn.metrics import average_precision_score, roc_auc_score
        a.plot(fpr, tpr, color=COLORS[name], label=f'{name} ({roc_auc_score(data.label, data[name]):.3f})')
        if name != 'Zero-R':  # score constant : sa « courbe » PR se réduit à la prévalence (pointillés)
            b.plot(r, p, color=COLORS[name], label=f'{name} ({average_precision_score(data.label, data[name]):.3f})')
    a.plot([0, 1], [0, 1], ls=':', c='k', lw=.8)
    b.axhline(data.label.mean(), ls=':', c='k', lw=.8)
    a.set(xlabel='Taux de faux positifs', ylabel='Rappel', title=f'ROC {suffix} (AUC)')
    b.set(xlabel='Rappel', ylabel='Précision', title=f'Précision-rappel {suffix} (AP)')
    a.legend(fontsize=8); b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / f'roc_pr_{suffix}.png', dpi=150); plt.close(fig)


def confusions(lot=LOT, out=FIGURES, file='predictions_validation.csv', suffix='2024'):
    data = pd.read_csv(lot / file)
    manifest = json.loads((lot / 'manifest.json').read_text(encoding='utf-8'))['models']
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, name in zip(axes.ravel(), MANDATORY):
        t = manifest[name]['threshold_2024']
        cm = confusion_matrix(data.label, data[name] >= t, labels=[0, 1])
        ax.imshow(cm, cmap='Oranges')
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f'{v:,}', ha='center', va='center', fontsize=11,
                    color='white' if v > cm.max() / 2 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Prédit 0', 'Prédit 1'],
               yticklabels=['Réel 0', 'Réel 1'], title=f'{name} · seuil {t:.2f}')
    fig.suptitle(f'Matrices de confusion {suffix} (seuils fixés sur 2024)')
    fig.tight_layout(); fig.savefig(out / f'confusions_{suffix}.png', dpi=150); plt.close(fig)


def before_after(lot=LOT, out=FIGURES):
    cv = pd.read_csv(lot / 'cv_summary.csv')
    val = pd.read_csv(lot / 'validation_2024.csv')
    val = val[val.operating_point.eq('0.50')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    names = [n for n in MANDATORY if n != 'Zero-R']
    x = np.arange(len(names))
    for ax, frame, col, title in [(a, cv, 'cv_average_precision_mean', 'Average Precision CV (5 plis)'),
                                  (b, val, 'average_precision', 'Average Precision validation 2024')]:
        for k, (stage, color) in enumerate([('défaut', '#bdbdbd'), ('optimisé', '#F58E51')]):
            vals = [frame[(frame.model == n) & (frame.stage == stage)][col].iloc[0] for n in names]
            err = None
            if ax is a:
                err = [cv[(cv.model == n) & (cv.stage == stage)]['cv_average_precision_std'].iloc[0] for n in names]
            ax.bar(x + (k - .5) * .38, vals, .38, yerr=err, color=color, label=stage, capsize=3)
        ax.set_xticks(x, names, rotation=20); ax.set_title(title)
    a.set_ylabel('Average Precision'); a.legend()
    fig.tight_layout(); fig.savefig(out / 'avant_apres.png', dpi=150); plt.close(fig)


def thresholds(lot=LOT, out=FIGURES):
    table = pd.read_csv(lot / 'thresholds_2024.csv')
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in MANDATORY[1:]:
        part = table[table.model == name]
        ax.plot(part.threshold, part.f1, color=COLORS[name], label=name)
    ax.set(xlabel='Seuil de décision', ylabel='F1 classe 1 (2024)', title='Choix du seuil sur 2024')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / 'seuils_2024.png', dpi=150); plt.close(fig)


def effects(stats=STATS / 'data', out=FIGURES):
    mw = pd.read_csv(stats / 'mann_whitney.csv').sort_values('rank_biserial')
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(mw.variable, mw.rank_biserial, color=np.where(mw.rank_biserial > 0, '#e15759', '#4c78a8'))
    for s in (-.11, .11, -.28, .28, -.43, .43):
        ax.axvline(s, color='k', lw=.4, ls=':')
    ax.set(xlabel='Corrélation bisériale de rang (détection vs absence)',
           title='Mann–Whitney U sur le train 2012–2023')
    fig.tight_layout(); fig.savefig(out / 'mann_whitney_effets.png', dpi=150); plt.close(fig)


def main(test_lot=None):
    FIGURES.mkdir(parents=True, exist_ok=True)
    roc_pr(); confusions(); before_after(); thresholds(); effects()
    if test_lot:
        roc_pr(Path(test_lot), file='predictions.csv', suffix='2025')
        confusions_test(Path(test_lot))


def confusions_test(test_lot):
    # Le manifeste (seuils 2024) reste celui du lot de développement.
    data = pd.read_csv(test_lot / 'predictions.csv')
    tmp = FIGURES / '_tmp'
    tmp.mkdir(exist_ok=True)
    data.to_csv(tmp / 'predictions.csv', index=False)
    (tmp / 'manifest.json').write_text((LOT / 'manifest.json').read_text(encoding='utf-8'), encoding='utf-8')
    confusions(tmp, file='predictions.csv', suffix='2025')
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-lot', default=None)
    main(parser.parse_args().test_lot)

"""Figures du lot XGBoost/AdaBoost à partir des prédictions publiées."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.boosting_benchmark import LOT, MODELS  # noqa: E402
from src.siad03_extensions.data import ROOT  # noqa: E402

FIGURES = ROOT / 'figures/boosting'
COLORS = {'XGBoost': '#4c78a8', 'AdaBoost': '#e15759'}


def roc_pr(lot=LOT, out=FIGURES, file='predictions_validation.csv', suffix='2024'):
    data = pd.read_csv(lot / file)
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4.6))
    for name in MODELS:
        fpr, tpr, _ = roc_curve(data.label, data[name])
        precision, recall, _ = precision_recall_curve(data.label, data[name])
        roc.plot(fpr, tpr, color=COLORS[name],
                 label=f'{name} ({roc_auc_score(data.label, data[name]):.3f})')
        pr.plot(recall, precision, color=COLORS[name],
                label=f'{name} ({average_precision_score(data.label, data[name]):.3f})')
    roc.plot([0, 1], [0, 1], ls=':', c='k', lw=.8)
    pr.axhline(data.label.mean(), ls=':', c='k', lw=.8)
    roc.set(xlabel='Taux de faux positifs', ylabel='Rappel', title=f'ROC {suffix} (AUC)')
    pr.set(xlabel='Rappel', ylabel='Précision', title=f'Précision-rappel {suffix} (AP)')
    roc.legend(fontsize=8)
    pr.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f'roc_pr_{suffix}.png', dpi=150)
    plt.close(fig)


def normalized_confusions(lot=LOT, out=FIGURES, file='predictions_validation.csv', suffix='2024'):
    data = pd.read_csv(lot / file)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(10, 4.4))
    for ax, name in zip(np.atleast_1d(axes), MODELS):
        counts = confusion_matrix(data.label, data[name] >= 0.5, labels=[0, 1])
        normalized = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
        for (row, col), value in np.ndenumerate(normalized):
            ax.text(col, row, f'{value:.1%}\n({counts[row, col]:,})', ha='center', va='center',
                    fontsize=10, color='white' if value > .55 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Prédit 0', 'Prédit 1'],
               yticklabels=['Réel 0', 'Réel 1'], title=f'{name} · seuil 0,50')
    fig.suptitle(f'Matrices de confusion normalisées par ligne · validation {suffix}')
    fig.tight_layout()
    fig.savefig(out / f'confusions_normalisees_{suffix}.png', dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    roc_pr()
    normalized_confusions()
    print('Figures écrites dans', FIGURES.relative_to(ROOT))


if __name__ == '__main__':
    main()

"""Tests statistiques justifiés : variables (train 2012–2023) et comparaison de modèles.

Partie A — données, train uniquement (2024 et 2025 ne sont jamais lus ici) :

1. Shapiro–Wilk et coefficients d'asymétrie : vérifier l'hypothèse de normalité
   avant de choisir un test paramétrique (test t, ANOVA) ou de rang.
2. Mann–Whitney U par prédicteur (détection vs absence) : deux échantillons
   indépendants, distributions non normales, échelle au moins ordinale ;
   taille d'effet par corrélation bisériale de rang ; correction de
   Benjamini–Hochberg pour 24 comparaisons.
3. Khi-deux d'indépendance mois × label et classe de FWI × label, avec V de
   Cramér : deux variables qualitatives, effectifs attendus tous > 5.
4. Kruskal–Wallis par prédicteur entre les cinq mois de la saison : comparer
   des distributions sur k > 2 groupes indépendants sans hypothèse de
   normalité ; taille d'effet epsilon-carré ; correction de Benjamini–Hochberg.
5. Corrélations de Spearman entre prédicteurs : relations monotones non
   linéaires, robustes aux extrêmes ; repère la redondance qui viole
   l'indépendance conditionnelle supposée par Naïve Bayes.

Partie B — modèles, à partir du lot ``results/optimisation_kfold`` :

6. Test de Friedman sur l'Average Precision des cinq plis (mesures appariées
   par pli, six modèles, aucune hypothèse de normalité avec cinq valeurs).
7. Test de McNemar exact entre le modèle retenu et chaque autre modèle sur 2024 :
   mêmes observations classées par deux modèles, on compare les désaccords.

Limite commune : les cellules-jours voisines dans l'espace et le temps ne sont
pas indépendantes ; les p-values des parties A et B (McNemar) sont donc
optimistes. Les tailles d'effet sont l'information principale.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.preprocessing import development_inputs
from src.siad03_extensions.data import ROOT, new_output, write_json

SEED = 42
SHAPIRO_N = 500


def bh_adjust(p):
    """p-values ajustées de Benjamini–Hochberg (contrôle du taux de fausses découvertes)."""
    p = np.asarray(p, dtype=float)
    if ((p < 0) | (p > 1)).any() or np.isnan(p).any():
        raise ValueError('p-values invalides.')
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(n)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def rank_biserial(u, n1, n0):
    """r = 2U/(n1·n0) − 1 : probabilité de supériorité recentrée, dans [−1, 1]."""
    return 2 * u / (n1 * n0) - 1


def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k else np.nan


def normality(train, features, n=SHAPIRO_N, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for col in features:
        for label in (0, 1):
            values = train.loc[train.label.eq(label), col].dropna().to_numpy()
            sample = rng.choice(values, size=min(n, len(values)), replace=False)
            w, p = stats.shapiro(sample)
            rows.append(dict(variable=col, label=label, n_sample=len(sample), shapiro_w=w,
                             p_value=p, skewness=stats.skew(values), excess_kurtosis=stats.kurtosis(values)))
    table = pd.DataFrame(rows)
    table['p_bh'] = bh_adjust(table.p_value)
    table['normal_at_5pct'] = table.p_bh >= 0.05
    return table


def mann_whitney(train, features):
    rows = []
    for col in features:
        pos = train.loc[train.label.eq(1), col].dropna()
        neg = train.loc[train.label.eq(0), col].dropna()
        u, p = stats.mannwhitneyu(pos, neg, alternative='two-sided', method='asymptotic')
        rows.append(dict(variable=col, n_fire=len(pos), n_no_fire=len(neg),
                         median_fire=pos.median(), median_no_fire=neg.median(), u_statistic=u,
                         p_value=p, rank_biserial=rank_biserial(u, len(pos), len(neg))))
    table = pd.DataFrame(rows)
    table['p_bh'] = bh_adjust(table.p_value)
    table['abs_effect'] = table.rank_biserial.abs()
    table['effect_size'] = pd.cut(table.abs_effect, [-np.inf, .11, .28, .43, np.inf],
                                  labels=['négligeable', 'faible', 'moyen', 'fort']).astype(str)
    return table.sort_values('abs_effect', ascending=False).reset_index(drop=True)


def chi_square(train):
    frame = train.assign(month=train.date.dt.month)
    # Classes de FWI fixées par les quartiles du train (pas de seuil externe aux unités incertaines).
    frame['fwi_class'] = pd.qcut(frame.fwi, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    rows, tables = [], {}
    for var in ('month', 'fwi_class'):
        table = pd.crosstab(frame[var], frame.label)
        chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
        rows.append(dict(variable=var, chi2=chi2, dof=dof, p_value=p, cramers_v=cramers_v(table),
                         min_expected=float(expected.min()), n=int(table.to_numpy().sum())))
        tables[var] = (table.assign(fire_rate=table[1] / table.sum(axis=1)).reset_index())
    return pd.DataFrame(rows), tables


def kruskal_wallis(train, features):
    """Comparer chaque prédicteur entre les cinq mois (juin à octobre)."""
    frame = train.assign(month=train.date.dt.month)
    months = sorted(frame.month.unique())
    if len(months) < 3:
        raise ValueError('Kruskal–Wallis requiert au moins trois groupes mensuels.')
    rows = []
    for col in features:
        groups = [frame.loc[frame.month.eq(month), col].dropna().to_numpy() for month in months]
        h, p = stats.kruskal(*groups)
        n = sum(len(group) for group in groups)
        # ε² = H/(n−1) : part de variance de rang attribuable au mois, dans [0, 1].
        epsilon_squared = max(0.0, float(h) / (n - 1)) if n > 1 else np.nan
        rows.append(dict(variable=col, n=n, groups=len(groups), h_statistic=h,
                         p_value=p, epsilon_squared=epsilon_squared))
    table = pd.DataFrame(rows)
    table['p_bh'] = bh_adjust(table.p_value)
    table['effect_size'] = pd.cut(table.epsilon_squared, [-np.inf, .01, .06, .14, np.inf],
                                  labels=['négligeable', 'faible', 'moyen', 'fort']).astype(str)
    return table.sort_values('epsilon_squared', ascending=False).reset_index(drop=True)


def spearman(train, features, threshold=0.9):
    rho = train[features].corr(method='spearman')
    pairs = [dict(variable_1=a, variable_2=b, spearman_rho=rho.loc[a, b])
             for i, a in enumerate(features) for b in features[i + 1:]
             if abs(rho.loc[a, b]) >= threshold]
    return rho, pd.DataFrame(pairs, columns=['variable_1', 'variable_2', 'spearman_rho'])


def data_tests(output):
    train, _, features, _, provenance = development_inputs()
    if not train.year.between(2012, 2023).all():
        raise ValueError('Les tests de données restent dans le train 2012–2023.')
    out = new_output(output)
    norm = normality(train, features)
    norm.to_csv(out / 'shapiro_wilk.csv', index=False)
    mw = mann_whitney(train, features)
    mw.to_csv(out / 'mann_whitney.csv', index=False)
    chi, tables = chi_square(train)
    chi.to_csv(out / 'chi2.csv', index=False)
    for name, table in tables.items():
        table.to_csv(out / f'chi2_table_{name}.csv', index=False)
    kw = kruskal_wallis(train, features)
    kw.to_csv(out / 'kruskal_wallis.csv', index=False)
    rho, pairs = spearman(train, features)
    rho.to_csv(out / 'spearman_matrix.csv')
    pairs.to_csv(out / 'spearman_redundant_pairs.csv', index=False)
    write_json(out / 'method.json', dict(
        population='train 2012–2023 uniquement', n_train=len(train), raw_sha256=provenance['raw_sha256'],
        alpha=0.05, correction='Benjamini–Hochberg (FDR) par famille de tests',
        tests=['Shapiro–Wilk', 'Mann–Whitney U', 'Khi-deux', 'Kruskal–Wallis', 'Spearman'],
        kruskal_groups='mois de juin à octobre',
        shapiro_sample=SHAPIRO_N, seed=SEED,
        limits=['Dépendance spatio-temporelle des cellules-jours : p-values optimistes.',
                'Négatifs appariés par le producteur : les taux de détection ne sont pas des risques absolus.',
                'Association statistique, pas causalité.']))
    return out


def friedman_cv(lot):
    """Friedman sur l'AP des cinq plis pour les modèles optimisés (Zero-R inclus)."""
    manifest = json.loads((lot / 'manifest.json').read_text(encoding='utf-8'))
    blocks = {}
    for name in manifest['models']:
        cv = pd.read_csv(lot / f'{name}_cv.csv')
        best = cv.loc[cv.rank_test_average_precision.idxmin()]
        blocks[name] = [best[f'split{i}_test_average_precision'] for i in range(manifest['n_splits'])]
    frame = pd.DataFrame(blocks)
    stat, p = stats.friedmanchisquare(*[frame[c] for c in frame])
    ranks = frame.rank(axis=1, ascending=False).mean().sort_values()
    return dict(statistic=float(stat), p_value=float(p), k_models=frame.shape[1],
                n_folds=frame.shape[0], mean_rank=ranks.to_dict()), frame


def mcnemar(y, pred_a, pred_b):
    """McNemar exact (binomial) sur les désaccords b et c."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    ok_a, ok_b = a == y, b == y
    n01 = int((ok_a & ~ok_b).sum())  # A juste, B faux
    n10 = int((~ok_a & ok_b).sum())  # A faux, B juste
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def model_tests(lot, output):
    lot = Path(lot)
    decision = json.loads((lot / 'decision.json').read_text(encoding='utf-8'))
    manifest = json.loads((lot / 'manifest.json').read_text(encoding='utf-8'))
    preds = pd.read_csv(lot / 'predictions_validation.csv')
    if not preds.year.eq(2024).all():
        raise ValueError('McNemar porte uniquement sur la validation 2024.')
    out = new_output(output)
    fried, frame = friedman_cv(lot)
    frame.index = [f'pli_{i + 1}' for i in range(len(frame))]
    frame.to_csv(out / 'friedman_folds_ap.csv', index_label='fold')
    write_json(out / 'friedman.json', fried)
    ref = decision['model']
    ref_pred = preds[ref] >= decision['threshold']
    rows = []
    for name, info in manifest['models'].items():
        if name == ref:
            continue
        other = preds[name] >= info['threshold_2024']
        n01, n10, p = mcnemar(preds.label, ref_pred, other)
        rows.append(dict(reference=ref, other=name, reference_right_other_wrong=n01,
                         reference_wrong_other_right=n10, p_value=p))
    table = pd.DataFrame(rows)
    table['p_bh'] = bh_adjust(table.p_value)
    table.to_csv(out / 'mcnemar_2024.csv', index=False)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('part', choices=['data', 'models'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lot', type=Path, default=ROOT / 'results/optimisation_kfold')
    args = parser.parse_args()
    data_tests(args.output) if args.part == 'data' else model_tests(args.lot, args.output)

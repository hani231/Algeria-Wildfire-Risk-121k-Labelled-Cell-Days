"""Interprétation du modèle gelé : importance par permutation et règles d'un arbre lisible.

Analyse descriptive postérieure au gel ; aucune sortie ne modifie la décision.

* Importance par permutation (2024) : baisse d'Average Precision quand on
  mélange une variable, pour le SVM retenu et pour la forêt optimisée. Elle
  vaut pour tout modèle, contrairement à l'importance d'impureté (arbres).
  Les variables très corrélées se partagent l'information : en mélanger une
  seule sous-estime souvent l'importance du groupe.
* Arbre de profondeur 3 appris sur le train : règles lisibles par un
  forestier, dont l'AP 2024 est comparée à celle des modèles complets.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src.optimisation import LOT, SEED  # noqa: E402
from src.preprocessing import development_inputs  # noqa: E402
from src.siad03_extensions.data import ROOT, new_output, write_json  # noqa: E402

REPEATS = 5


def importance(model, X, y, repeats=REPEATS, seed=SEED):
    result = permutation_importance(model, X, y, scoring='average_precision', n_repeats=repeats,
                                    random_state=seed, n_jobs=1)
    return pd.DataFrame({'variable': X.columns, 'ap_drop_mean': result.importances_mean,
                         'ap_drop_std': result.importances_std}).sort_values('ap_drop_mean', ascending=False)


def readable_tree(train, features, seed=SEED):
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500, class_weight='balanced', random_state=seed)
    X = train[features].fillna(train[features].median())
    tree.fit(X, train.label)
    return tree, rules_text(tree, list(features), X, train.label)


def rules_text(tree, names, X, y):
    """Règles « si … alors » avec la part réelle de détections du train dans chaque feuille."""
    t = tree.tree_
    leaves = tree.apply(X)
    lines = []

    def walk(node, conditions):
        if t.children_left[node] == -1:
            mask = leaves == node
            rate = float(np.asarray(y)[mask].mean())
            lines.append(f"SI {' ET '.join(conditions)} ALORS part de détections = {rate:.1%} "
                         f"(n = {int(mask.sum()):,})")
            return
        name, threshold = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conditions + [f'{name} <= {threshold:.1f}'])
        walk(t.children_right[node], conditions + [f'{name} > {threshold:.1f}'])

    walk(0, [])
    return '\n'.join(lines) + '\n'


def run(output, models=('SVM', 'Random Forest')):
    train, val, features, _, _ = development_inputs()
    out = new_output(output)
    decision = json.loads((LOT / 'decision.json').read_text(encoding='utf-8'))
    tables = {}
    for name in models:
        model = joblib.load(LOT / f'{name}.joblib')
        table = importance(model, val[features], val.label)
        table.to_csv(out / f"permutation_{name.replace(' ', '_')}.csv", index=False)
        tables[name] = table
        print(name, table.head(5).round(4).to_string(index=False), flush=True)
    tree, rules = readable_tree(train, features)
    (out / 'arbre_profondeur3.txt').write_text(rules, encoding='utf-8')
    Xv = val[features].fillna(train[features].median())
    score = tree.predict_proba(Xv)[:, 1]
    write_json(out / 'summary.json', dict(
        decision_model=decision['model'], repeats=REPEATS, scoring='average_precision', cohort='validation 2024',
        tree=dict(max_depth=3, min_samples_leaf=500, leaves=int(tree.get_n_leaves()),
                  ap_2024=float(average_precision_score(val.label, score)),
                  roc_auc_2024=float(roc_auc_score(val.label, score)))))
    fig, axes = plt.subplots(1, len(models), figsize=(11, 5.5), sharex=False)
    for ax, name in zip(np.atleast_1d(axes), models):
        t = tables[name].head(12).iloc[::-1]
        ax.barh(t.variable, t.ap_drop_mean, xerr=t.ap_drop_std, color='#F58E51', capsize=2)
        ax.axvline(0, color='k', lw=.6)
        ax.set(title=f'{name} · validation 2024', xlabel='Baisse moyenne de l’AP (5 permutations)')
    fig.tight_layout()
    figures = ROOT / 'figures/optimisation'
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / 'importance_permutation.png', dpi=150)
    plt.close(fig)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)

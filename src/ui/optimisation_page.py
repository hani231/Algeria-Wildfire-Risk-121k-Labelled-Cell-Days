"""Model Arena et Scientific Insights : lot K-Fold (K = 5) et tests statistiques."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.siad03_extensions.data import ROOT

LOT = ROOT / 'results/optimisation_kfold'
STATS = ROOT / 'results/statistical_tests'
INTERP = ROOT / 'results/interpretation'
MANDATORY = ('Zero-R', 'GaussianNB', 'DecisionTree', 'Random Forest', 'K-NN', 'SVM')
LABELS = {'accuracy': 'Accuracy', 'precision': 'Précision', 'recall': 'Rappel', 'f1': 'F1 classe 1',
          'f1_macro': 'F1 macro', 'f1_weighted': 'F1 pondéré', 'balanced_accuracy': 'Accuracy équilibrée',
          'roc_auc': 'ROC-AUC', 'average_precision': 'PR-AUC (AP)', 'threshold': 'Seuil'}


def available():
    return (LOT / 'decision.json').is_file()


@st.cache_data
def lot_tables():
    manifest = json.loads((LOT / 'manifest.json').read_text(encoding='utf-8'))
    decision = json.loads((LOT / 'decision.json').read_text(encoding='utf-8'))
    return (manifest, decision, pd.read_csv(LOT / 'cv_summary.csv'),
            pd.read_csv(LOT / 'validation_2024.csv'), pd.read_csv(LOT / 'predictions_validation.csv'),
            pd.read_csv(LOT / 'thresholds_2024.csv'))


def kfold_pipelines():
    """Pipelines optimisés pour Prediction Studio, avec leur seuil fixé sur 2024."""
    if not available():
        return {}
    manifest = json.loads((LOT / 'manifest.json').read_text(encoding='utf-8'))['models']
    return {f'{name} · K-Fold': (LOT / f'{name}.joblib', info['threshold_2024'])
            for name, info in manifest.items() if (LOT / f'{name}.joblib').is_file()}


def _curves(preds, names):
    roc, pr = [], []
    for name in names:
        fpr, tpr, _ = roc_curve(preds.label, preds[name])
        p, r, _ = precision_recall_curve(preds.label, preds[name])
        roc.append(pd.DataFrame({'Taux de faux positifs': fpr, 'Rappel': tpr, 'Modèle': name}))
        pr.append(pd.DataFrame({'Rappel': r, 'Précision': p, 'Modèle': name}))
    return pd.concat(roc), pd.concat(pr)


def _line(frame, x, y, title):
    return alt.Chart(frame.reset_index()).mark_line().encode(
        x=alt.X(x, scale=alt.Scale(domain=[0, 1])), y=alt.Y(y, scale=alt.Scale(domain=[0, 1])),
        color='Modèle:N', order='index:Q', tooltip=['Modèle', x, y]).properties(title=title, height=320)


def confusion(label, score, threshold):
    pred = np.asarray(score) >= threshold
    label = np.asarray(label).astype(bool)
    return pd.DataFrame([[int((~label & ~pred).sum()), int((~label & pred).sum())],
                         [int((label & ~pred).sum()), int((label & pred).sum())]],
                        index=['Réel 0', 'Réel 1'], columns=['Prédit 0', 'Prédit 1'])


def boosting_kfold():
    """XGBoost et AdaBoost d'IASD17 sur les mêmes plis K-Fold (lot results/boosting_kfold)."""
    path = ROOT / 'results/boosting_kfold/validation_2024.csv'
    if not path.is_file():
        return
    table = pd.read_csv(path).set_index('model')
    table['ap_cv_std'] *= (5 / 4) ** .5  # le lot publie l'écart type à n ; l'application emploie n − 1
    shown = table[['ap_cv', 'ap_cv_std', 'average_precision_2024', 'roc_auc_2024', 'seuil_f1_2024', 'f1_2024',
                   'precision_2024', 'recall_2024']].rename(columns={
        'ap_cv': 'AP CV', 'ap_cv_std': 'Écart-type', 'average_precision_2024': 'AP 2024', 'roc_auc_2024': 'ROC-AUC 2024',
        'seuil_f1_2024': 'Seuil F1 2024', 'f1_2024': 'F1 2024', 'precision_2024': 'Précision 2024',
        'recall_2024': 'Rappel 2024'})
    with st.expander('Boosting (XGBoost, AdaBoost) sur les mêmes plis K-Fold'):
        st.dataframe(shown.round(3), width='stretch')
        st.caption('Lot d’IASD17 repris par SIAD03 : mêmes pipelines et grilles, sélection par AP sur les cinq plis '
                   'groupés par année. Comparaison descriptive : la décision gelée ne change pas et 2025 n’est pas lu.')


def optimisation():
    if not available():
        st.info('Le lot K-Fold n’est pas encore publié. Lancer `python -m src.optimisation --output …`.')
        return
    manifest, decision, cv, val, preds, sweep = lot_tables()
    st.subheader('Recherche systématique · K-Fold stratifié par années, K = 5')
    st.write('Chaque modèle réglable est optimisé sur le train 2012–2023 par GridSearchCV ou '
             'RandomizedSearchCV. Les années restent entières dans un pli. Le critère est '
             'l’Average Precision (aire précision-rappel), indépendante du seuil. 2024 sert à comparer '
             'les modèles et à fixer leur seuil. 2025 n’est pas lu par cette recherche.')
    search = pd.DataFrame([dict(Modèle=n, Recherche={'grid': 'GridSearchCV', 'random': 'RandomizedSearchCV'}[i['search']],
                                Candidats=i['candidates'], Ajustements=i['candidates'] * manifest['n_splits'],
                                **{'Lignes par ajustement': int(np.mean(i['fit_rows_per_fold']))},
                                **{'Durée (s)': round(i['cv_seconds'])})
                           for n, i in manifest['models'].items()])
    st.dataframe(search, hide_index=True, width='stretch')
    st.markdown('#### Avant / après optimisation')
    metric = st.selectbox('Métrique de validation croisée', ['average_precision', 'roc_auc', 'f1', 'f1_macro',
                                                            'balanced_accuracy'], format_func=LABELS.get,
                          key='arena_kfold_metric')
    table = cv.pivot(index='model', columns='stage', values=f'cv_{metric}_mean').reindex(MANDATORY)
    std = cv.pivot(index='model', columns='stage', values=f'cv_{metric}_std').reindex(MANDATORY)
    table['gain'] = table['optimisé'] - table['défaut']
    shown = table.round(4).astype(str)
    for stage in ('défaut', 'optimisé'):
        shown[stage] = [f'{m:.4f} ± {s:.4f}' for m, s in zip(table[stage], std[stage])]
    st.dataframe(shown.rename(columns={'défaut': 'Défaut (moy. ± écart-type)',
                                       'optimisé': 'Optimisé (moy. ± écart-type)', 'gain': 'Gain'}),
                 width='stretch')
    with st.expander('Meilleurs hyperparamètres retenus'):
        for name, info in manifest['models'].items():
            st.write(f'**{name}**')
            st.json(info['best_params'], expanded=False)
    st.markdown('#### Validation 2024 · tableau multicritère')
    point = st.radio('Point de fonctionnement', ['seuil F1 2024', '0.50'], horizontal=True, key='arena_kfold_point')
    keys = ['threshold', 'accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'f1_weighted',
            'balanced_accuracy', 'roc_auc', 'average_precision']
    part = val[(val.stage == 'optimisé') & (val.operating_point == point)].set_index('model')[keys]
    st.dataframe(part.rename(columns=LABELS).round(3), width='stretch')
    st.caption(f"Décision gelée : **{decision['model']}** au seuil **{decision['threshold']:.2f}** "
               f"(PR-AUC 2024 = {decision['average_precision_2024']:.3f}). Règle : {decision['rule']}")
    boosting_kfold()
    roc, pr = _curves(preds, MANDATORY)
    left, right = st.columns(2)
    left.altair_chart(_line(roc, 'Taux de faux positifs', 'Rappel', 'Courbes ROC 2024'), width='stretch')
    right.altair_chart(_line(pr, 'Rappel', 'Précision', 'Courbes précision-rappel 2024'), width='stretch')
    st.markdown('#### Matrice de confusion et erreurs')
    name = st.selectbox('Modèle', MANDATORY, index=MANDATORY.index(decision['model']), key='arena_kfold_model')
    threshold = st.slider('Seuil', 0.05, 0.95, float(manifest['models'][name]['threshold_2024']), 0.05,
                          key='arena_kfold_threshold')
    matrix = confusion(preds.label, preds[name], threshold)
    cols = st.columns([1, 1.4])
    cols[0].table(matrix)
    fp, fn = matrix.loc['Réel 0', 'Prédit 1'], matrix.loc['Réel 1', 'Prédit 0']
    cols[1].write(f'**{fp:,} faux positifs** : alertes sur des cellules-jours sans détection. '
                  f'**{fn:,} faux négatifs** : détections manquées. Pour la surveillance des feux, un faux '
                  'négatif coûte plus cher qu’une fausse alerte ; un seuil bas augmente le rappel au prix '
                  'de la précision.')
    months = preds.assign(month=pd.to_datetime(preds.date).dt.month, pred=preds[name] >= threshold)
    errors = months.groupby('month').apply(lambda g: pd.Series({
        'Cellules-jours': len(g), 'Détections': int(g.label.sum()),
        'Faux positifs': int((g.pred & g.label.eq(0)).sum()),
        'Faux négatifs': int((~g.pred & g.label.eq(1)).sum())}), include_groups=False)
    st.dataframe(errors, width='stretch')
    chart = alt.Chart(sweep[sweep.model.ne('Zero-R')]).mark_line().encode(
        x=alt.X('threshold', title='Seuil'), y=alt.Y('f1', title='F1 2024'), color=alt.Color('model', title='Modèle'),
        tooltip=['model', 'threshold', 'f1', 'precision', 'recall']).properties(height=280, title='F1 selon le seuil')
    st.altair_chart(chart, width='stretch')
    model_tests()
    interpretation()
    st.caption('Le résultat du modèle retenu sur 2025 est présenté dans l’onglet « Test final 2025 ».')


def model_tests():
    folder = STATS / 'models'
    if not (folder / 'friedman.json').is_file():
        return
    st.markdown('#### Les écarts entre modèles sont-ils significatifs ?')
    fried = json.loads((folder / 'friedman.json').read_text(encoding='utf-8'))
    st.write(f"Friedman sur l’AP des 5 plis : χ² = {fried['statistic']:.2f}, p = {fried['p_value']:.4f} "
             f"({fried['k_models']} modèles). Rang moyen (1 = meilleur) :")
    st.dataframe(pd.Series(fried['mean_rank'], name='Rang moyen').to_frame(), width='stretch')
    mc = pd.read_csv(folder / 'mcnemar_2024.csv')
    st.dataframe(mc.rename(columns={'reference': 'Référence', 'other': 'Comparé',
                                    'reference_right_other_wrong': 'Réf. juste / autre faux',
                                    'reference_wrong_other_right': 'Réf. faux / autre juste',
                                    'p_value': 'p (McNemar exact)', 'p_bh': 'p ajustée BH'}),
                 hide_index=True, width='stretch')
    st.caption('McNemar compare les désaccords des deux modèles sur les mêmes cellules-jours 2024. '
               'La dépendance spatio-temporelle rend ces p-values optimistes.')


def interpretation():
    if not (INTERP / 'summary.json').is_file():
        return
    st.markdown('#### Quelles variables comptent ? (importance par permutation, 2024)')
    summary = json.loads((INTERP / 'summary.json').read_text(encoding='utf-8'))
    files = sorted(INTERP.glob('permutation_*.csv'))
    cols = st.columns(len(files))
    for col, path in zip(cols, files):
        name = path.stem.removeprefix('permutation_').replace('_', ' ')
        table = pd.read_csv(path).head(10)
        col.altair_chart(alt.Chart(table).mark_bar(color='#F58E51').encode(
            x=alt.X('ap_drop_mean', title='Baisse moyenne de l’AP'), y=alt.Y('variable', sort='-x', title=None),
            tooltip=['variable', alt.Tooltip('ap_drop_mean', format='.4f'), alt.Tooltip('ap_drop_std', format='.4f')]
        ).properties(height=260, title=name), width='stretch')
    st.caption('Baisse d’Average Precision quand on mélange une variable (5 répétitions). Les variables '
               'corrélées se partagent l’information : en mélanger une seule sous-estime le groupe.')
    tree = summary['tree']
    st.markdown(f"**Règles lisibles** · arbre de profondeur {tree['max_depth']}, {tree['leaves']} feuilles, "
                f"AP 2024 = {tree['ap_2024']:.3f} (ROC-AUC {tree['roc_auc_2024']:.3f})")
    st.code((INTERP / 'arbre_profondeur3.txt').read_text(encoding='utf-8'), language=None)
    st.caption('Part de détections mesurée sur le train dans chaque feuille. L’arbre sert à expliquer, '
               'pas à décider : son AP est inférieure à celle des modèles complets.')


def statistical_tests():
    folder = STATS / 'data'
    if not (folder / 'method.json').is_file():
        st.info('Tests statistiques non publiés.')
        return
    st.subheader('Tests statistiques sur le train 2012–2023')
    norm = pd.read_csv(folder / 'shapiro_wilk.csv')
    st.markdown('**1. Shapiro–Wilk.** Avant de choisir un test, on vérifie la normalité de chaque variable '
                f'par classe (échantillons de 500). {int((~norm.normal_at_5pct).sum())} des {len(norm)} '
                'combinaisons rejettent la normalité après correction BH : on privilégie des tests de rang.')
    with st.expander('Détail Shapiro–Wilk'):
        st.dataframe(norm.round(4), hide_index=True, width='stretch')
    mw = pd.read_csv(folder / 'mann_whitney.csv')
    st.markdown('**2. Mann–Whitney U.** Deux groupes indépendants (détection / absence), distributions non '
                'normales : on compare les rangs. La taille d’effet est la corrélation bisériale de rang.')
    chart = alt.Chart(mw).mark_bar().encode(
        x=alt.X('rank_biserial', title='Corrélation bisériale de rang'), y=alt.Y('variable', sort='-x', title=None),
        color=alt.condition('datum.rank_biserial > 0', alt.value('#e15759'), alt.value('#4c78a8')),
        tooltip=['variable', 'median_fire', 'median_no_fire', 'rank_biserial', 'p_bh', 'effect_size'])
    st.altair_chart(chart.properties(height=520), width='stretch')
    chi = pd.read_csv(folder / 'chi2.csv')
    st.markdown('**3. Khi-deux d’indépendance.** Deux variables qualitatives (mois ou quartile FWI × label) '
                'et effectifs attendus > 5 ; le V de Cramér mesure l’intensité.')
    st.dataframe(chi.round(4), hide_index=True, width='stretch')
    which = st.radio('Table de contingence', ['month', 'fwi_class'], horizontal=True, key='stats_chi_table')
    st.dataframe(pd.read_csv(folder / f'chi2_table_{which}.csv').round(3), hide_index=True, width='stretch')
    pairs = pd.read_csv(folder / 'spearman_redundant_pairs.csv')
    st.markdown('**4. Spearman.** Corrélation de rang (relations monotones, robuste aux extrêmes). '
                f'{len(pairs)} paires dépassent |ρ| = 0,9 : redondance qui contredit l’indépendance '
                'conditionnelle de Naïve Bayes.')
    st.dataframe(pairs.round(3), hide_index=True, width='stretch')
    st.caption('Les cellules-jours voisines ne sont pas indépendantes : les p-values sont optimistes et les '
               'tailles d’effet constituent l’information principale. Association, pas causalité.')

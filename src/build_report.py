"""Compiler le rapport et contrôler ses tableaux à partir des résultats publiés."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from src.models import LOT
from src.siad03_extensions.data import ROOT

SOURCE = ROOT / 'docs/Rapport_MiniProject.md'
OUTPUT = ROOT / 'docs/Rapport_MiniProject.pdf'
# GridSearchCV publie un écart type divisé par n ; tous les tableaux du rapport utilisent n − 1 (cinq plis).
SAMPLE_STD = (5 / 4) ** 0.5
LONG_TABLE = 12  # au-delà, un tableau peut se poursuivre sur la page suivante, en-têtes répétés


def pandoc_binary():
    """Trouver Pandoc dans le PATH, sinon dans le binaire fourni par pypandoc."""
    found = shutil.which('pandoc')
    if found:
        return found
    try:
        import pypandoc
        return pypandoc.get_pandoc_path()
    except (ImportError, OSError):
        return 'pandoc'


def format_value(value):
    return f'{value:.3f}'.replace('.', ',') if isinstance(value, float) else str(value)


def decimal(value, digits=3, sign=False):
    """Nombre à virgule, vrai signe moins et signe plus facultatif."""
    text = f'{value:+.{digits}f}' if sign else f'{value:.{digits}f}'
    return text.replace('.', ',').replace('-', '−')


def interval(low, high):
    return f'[{decimal(low)} ; {decimal(high)}]'


def french_range(stratum):
    """« (26.3, 30.2] » devient « 26,3 à 30,2 » ; les bornes infinies deviennent « ≤ » et « > »."""
    low, high = stratum.strip('(]').replace('.', ',').split(', ')
    return f'≤ {high}' if low == '-inf' else f'> {low}' if high == 'inf' else f'{low} à {high}'


def table(frame, caption=''):
    # Tables compactes : les en-têtes et noms de modèles gardent leur largeur naturelle.
    from string import Template
    def escape(value):
        return value.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')
    rows = [list(frame.columns), *frame.itertuples(index=False, name=None)]
    body = '\n'.join(' & '.join(escape(format_value(v)) for v in row) + r' \\'
                     for row in rows)
    return Template(r"""\begin{center}\small
$caption
\begin{tabular}{$align}
\hline
$body
\hline
\end{tabular}
\end{center}""").substitute(align='l'+'r'*(len(frame.columns)-1), body=body,
                                              caption=rf'\emph{{{escape(caption)}}}\\' if caption else '')


def boosting_tables():
    """Tableaux du lot complémentaire XGBoost/AdaBoost (validation 2024)."""
    lot = ROOT/'results/boosting/benchmark'
    metrics = pd.read_csv(lot/'metrics.csv').set_index('model')
    summary = json.loads((lot/'search_summary.json').read_text())
    rows = []
    for name in ('XGBoost', 'AdaBoost'):
        cv = pd.read_csv(lot/f'{name}_cv.csv')
        best = cv.loc[cv.mean_test_f1.idxmax()]
        params = summary[name]['best_params']
        rows.append({'Modèle': name,
                     'Taux': params['classifieur__learning_rate'],
                     'Profondeur': params.get('classifieur__max_depth', '—'),
                     'Arbres': params['classifieur__n_estimators'],
                     'F1 CV': best.mean_test_f1,
                     'AP CV': best.mean_test_average_precision,
                     'ROC-AUC CV': best.mean_test_roc_auc})
    core = metrics.rename_axis('Modèle').reset_index()
    columns = {'accuracy': 'Acc.', 'precision': 'Préc.', 'recall': 'Rappel', 'f1': 'F1',
               'roc_auc': 'ROC', 'average_precision': 'AP', 'brier': 'Brier'}
    normalized = []
    for _, row in core.iterrows():
        total0, total1 = row.tn + row.fp, row.fn + row.tp
        normalized.append({'Modèle': row['Modèle'], 'Classe réelle': 0,
                           'Prédit 0 (%)': 100*row.tn/total0, 'Prédit 1 (%)': 100*row.fp/total0})
        normalized.append({'Modèle': row['Modèle'], 'Classe réelle': 1,
                           'Prédit 0 (%)': 100*row.fn/total1, 'Prédit 1 (%)': 100*row.tp/total1})
    return {
        'BOOST_CV': pd.DataFrame(rows),
        'BOOST_SCORES': core[['Modèle', *columns]].rename(columns=columns),
        'BOOST_CONFUSIONS': core[['Modèle', 'tn', 'fp', 'fn', 'tp']].rename(
            columns={'tn': 'VN', 'fp': 'FP', 'fn': 'FN', 'tp': 'VP'}),
        'BOOST_NORMALISEES': pd.DataFrame(normalized),
    }


def published_tables():
    metrics = pd.read_csv(LOT/'metrics.csv').set_index('model')
    columns = {'accuracy':'Acc.', 'precision':'Préc.', 'recall':'Rappel', 'f1':'F1',
               'balanced_accuracy':'Acc. éq.', 'roc_auc':'ROC', 'average_precision':'AP'}
    core = metrics.rename_axis('Modèle').reset_index()
    ablation = pd.read_csv(LOT/'ablation_train.csv').groupby('groupe',sort=False)[['f1','average_precision']].mean()
    years = json.loads((ROOT/'config/protocole.json').read_text())['cv_annees_validation']
    folds = []
    for name in metrics.index:
        search = pd.read_csv(LOT/f'{name}_cv.csv')
        selected = search.loc[search.mean_test_score.idxmax()]
        scores = {str(year): selected[f'split{i}_test_score'] for i, year in enumerate(years)}
        folds.append({'Modèle': name, **scores, 'Moy.': selected.mean_test_score,
                      'Éc. type': float(np.std(list(scores.values()), ddof=1))})
    sizes = pd.read_csv(ROOT/'results/post_freeze/size_2024/learning_curves.csv')
    summary = sizes.groupby(['model', 'n_fit']).agg(
        F1=('f1', 'mean'), dispersion=('f1', 'std'), fit=('fit_seconds', 'mean'),
        predict=('predict_seconds', 'mean')).reset_index()
    summary.columns = ['Modèle', 'Lignes', 'F1', 'Éc. type', 'Ajust. (s)', 'Préd. (s)']
    diagnostic = pd.read_csv(ROOT/'results/post_freeze/kfold_train/folds.csv')
    paired = diagnostic.groupby('model')[['f1_fit','f1_check']].mean().reindex(metrics.index)
    paired['Chronologique'] = metrics.cv_f1
    paired = paired.rename(columns={'f1_fit':'KFold apprentissage', 'f1_check':'KFold validation'})
    statistics = []
    for pairing, suffix in [('Cellule et année', 'principal'), ('Cellule, année et mois', 'sensibilite_mois')]:
        effects = pd.read_csv(ROOT/f'results/audit_siad03/statistiques_{suffix}.csv').set_index('variable')
        statistics.append({'Appariement': pairing, 'Température maximale (°C)': effects.at['temp_max', 'ecart_annuel_moyen'],
                           'Humidité moyenne (points)': effects.at['rh_mean', 'ecart_annuel_moyen']})
    return {**kfold_tables(), **boosting_tables(), **decision_tables(),
        'QUALITE': quality_table(),
        'APPARIEMENTS': pd.DataFrame(statistics),
        'KFOLD': paired.rename_axis('Modèle').reset_index(),
        'PLIS': pd.DataFrame(folds), 'TAILLES': summary,
        'SCORES': core[['Modèle',*columns]].rename(columns=columns),
        'COUTS': core[['Modèle','cv_f1','search_seconds','fit_seconds','predict_seconds']].rename(columns={
            'cv_f1':'F1 CV','search_seconds':'Recherche (s)','fit_seconds':'Ajustement (s)','predict_seconds':'Scores (s)'}),
        'CONFUSIONS': core[['Modèle','tn','fp','fn','tp']].rename(columns={'tn':'VN','fp':'FP','fn':'FN','tp':'VP'}),
        'ABLATION': ablation.rename_axis('Variables').reset_index().rename(columns={'f1':'F1 moyen','average_precision':'AP moyenne'}),
    }


def quality_table(rows=8):
    """Variables dont la part hors des moustaches de Tukey est la plus élevée (train 2012–2023)."""
    data = pd.read_csv(ROOT/'results/qualite_variables/variables_train.csv').head(rows)
    return pd.DataFrame({'Variable': data.variable, 'Hors moustaches (%)': [decimal(100*v, 1) for v in data.part_extremes],
                         'Asymétrie': [decimal(v, 2) for v in data.asymetrie], 'Minimum': [decimal(v, 2) for v in data['min']],
                         'Médiane': [decimal(v, 2) for v in data.mediane], 'Maximum': [decimal(v, 2) for v in data['max']]})


def alert_table(folder):
    alerts = pd.read_csv(ROOT/f'results/{folder}/thresholds.csv')
    alerts['threshold'] = [decimal(v, 2) for v in alerts.threshold]
    return alerts[['threshold', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1']].rename(columns={
        'threshold': 'Seuil', 'tp': 'VP', 'fp': 'FP', 'fn': 'FN', 'precision': 'Précision', 'recall': 'Rappel', 'f1': 'F1'})


def decision_tables():
    """Modèle retenu (lot K-Fold) : seuils, erreurs et incertitude 2024 ; les deux décisions sur 2025."""
    lot = ROOT/'results/analyse_2024_kfold'
    errors = pd.read_csv(lot/'erreurs_2024.csv')
    temperature = errors.loc[errors.dimension.eq('temp_max'), ['stratum', 'n', 'tp', 'fp', 'fn', 'tn', 'recall']].copy()
    temperature['stratum'] = temperature.stratum.map(french_range)
    spread = pd.read_csv(lot/'intervalles_2024.csv')
    spread = spread[spread.bloc.eq('jour') & ~spread.modele.str.contains('première étude')]
    reference = json.loads((ROOT/'results/optimisation_kfold/decision.json').read_text(encoding='utf-8'))['model']
    uncertainty = pd.DataFrame([{
        'Modèle': r.modele, 'AP 2024': r.ap, 'IC 95 % (AP)': interval(r.ap_bas, r.ap_haut), 'ROC-AUC': r.roc_auc,
        'IC 95 % (ROC-AUC)': interval(r.roc_bas, r.roc_haut),
        f'Écart d’AP au {reference}': 'référence' if r.modele == reference else decimal(r.ecart_ap, sign=True),
        'IC 95 % (écart)': '—' if r.modele == reference else interval(r.ecart_bas, r.ecart_haut)}
        for r in spread.itertuples()])
    decisions = []
    for label, folder in (('Première : SVM linéaire', 'test_final'), ('Retenue : SVM polynomial', 'test_final_kfold')):
        r = json.loads((ROOT/f'results/{folder}/result.json').read_text(encoding='utf-8'))
        decisions.append({'Décision': label, 'Seuil': decimal(r['threshold'], 2), 'VP': r['tp'], 'FP': r['fp'], 'FN': r['fn'],
                          'VN': r['tn'], 'Préc.': r['precision'], 'Rappel': r['recall'], 'F1': r['f1'],
                          'ROC': r['roc_auc'], 'AP': r['average_precision']})
    return {
        'ALERTES': alert_table('alertes_2024_kfold'), 'ALERTES_1': alert_table('post_freeze/alerts_2024'),
        'TEMPERATURE': temperature.rename(columns={'stratum': 'Température maximale (°C)', 'n': 'Cellules-jours', 'tp': 'VP',
                                                   'fp': 'FP', 'fn': 'FN', 'tn': 'VN', 'recall': 'Rappel'}),
        'INCERTITUDE': uncertainty, 'DECISIONS_2025': pd.DataFrame(decisions),
    }


def kfold_tables():
    """Tableaux du lot K-Fold, des tests statistiques et du test 2025 associé."""
    lot, stats = ROOT/'results/optimisation_kfold', ROOT/'results/statistical_tests'
    manifest = json.loads((lot/'manifest.json').read_text())['models']
    search = pd.DataFrame([{'Modèle': n, 'Recherche': {'grid': 'Grille', 'random': 'Aléatoire'}[i['search']],
                            'Candidats': i['candidates'], 'Ajustements': 5*i['candidates'],
                            'Lignes par pli': int(sum(i['fit_rows_per_fold'])/5), 'Durée (s)': int(round(i['cv_seconds']))}
                           for n, i in manifest.items()])
    cv = pd.read_csv(lot/'cv_summary.csv')
    val = pd.read_csv(lot/'validation_2024.csv')
    def pick(frame, stage, col, extra=None):
        part = frame[frame.stage.eq(stage)] if extra is None else frame[frame.stage.eq(stage) & extra(frame)]
        return part.set_index('model')[col]
    at50 = lambda f: f.operating_point.eq('0.50')
    before = pd.DataFrame({'AP CV défaut': pick(cv, 'défaut', 'cv_average_precision_mean'),
                           'AP CV optimisé': pick(cv, 'optimisé', 'cv_average_precision_mean'),
                           'Écart-type': pick(cv, 'optimisé', 'cv_average_precision_std'),
                           'AP 2024 défaut': pick(val, 'défaut', 'average_precision', at50),
                           'AP 2024 optimisé': pick(val, 'optimisé', 'average_precision', at50)})
    before.insert(2, 'Gain CV', before['AP CV optimisé'] - before['AP CV défaut'])
    cols = {'threshold': 'Seuil', 'accuracy': 'Acc.', 'precision': 'Préc.', 'recall': 'Rappel', 'f1': 'F1',
            'f1_macro': 'F1 macro', 'f1_weighted': 'F1 pond.', 'roc_auc': 'ROC', 'average_precision': 'AP'}
    tuned = val[val.stage.eq('optimisé') & val.operating_point.ne('0.50')].set_index('model')[list(cols)]
    errors = val[val.stage.eq('optimisé') & val.operating_point.ne('0.50')].set_index('model')[['tp', 'fp', 'fn', 'tn']]
    tables = {
        'KF_RECHERCHE': search,
        'KF_AVANT_APRES': before.rename_axis('Modèle').reset_index(),
        'KF_2024': tuned.rename(columns=cols).rename_axis('Modèle').reset_index(),
        'KF_ERREURS': errors.rename(columns={'tp': 'VP', 'fp': 'FP', 'fn': 'FN', 'tn': 'VN'}).rename_axis('Modèle').reset_index(),
    }
    mw = pd.read_csv(stats/'data/mann_whitney.csv')
    tables['MANN_WHITNEY'] = mw[['variable', 'median_fire', 'median_no_fire', 'rank_biserial', 'effect_size']].rename(
        columns={'variable': 'Variable', 'median_fire': 'Médiane feu', 'median_no_fire': 'Médiane sans feu',
                 'rank_biserial': 'r bisérial', 'effect_size': 'Effet'})
    chi = pd.read_csv(stats/'data/chi2.csv')
    chi['variable'] = chi.variable.map({'month': 'Mois', 'fwi_class': 'Quartile FWI'})
    tables['KHI2'] = chi[['variable', 'chi2', 'dof', 'cramers_v', 'min_expected']].rename(
        columns={'variable': 'Croisement', 'chi2': 'Khi-deux', 'dof': 'ddl', 'cramers_v': 'V de Cramér',
                 'min_expected': 'Effectif attendu min.'})
    tables['SPEARMAN'] = pd.read_csv(stats/'data/spearman_redundant_pairs.csv').rename(
        columns={'variable_1': 'Variable 1', 'variable_2': 'Variable 2', 'spearman_rho': 'rho'})
    kw = pd.read_csv(stats/'data/kruskal_wallis.csv')
    kw = kw.loc[kw.variable.ne('doy')].head(10).copy()
    kw['h_statistic'] = kw.h_statistic.round().astype(int)
    kw['p_bh'] = kw.p_bh.map(lambda p: '< 0,001' if p < .001 else f'{p:.3f}'.replace('.', ','))
    tables['KRUSKAL'] = kw[['variable', 'h_statistic', 'epsilon_squared', 'effect_size', 'p_bh']].rename(
        columns={'variable': 'Variable', 'h_statistic': 'H', 'epsilon_squared': 'ε²',
                 'effect_size': 'Effet', 'p_bh': 'p BH'})
    folds = pd.read_csv(stats/'models/friedman_folds_ap.csv')
    folds['fold'] = folds.fold.str.replace('pli_', 'Pli ')
    tables['FRIEDMAN'] = folds.rename(columns={'fold': 'Pli'})
    mc = pd.read_csv(stats/'models/mcnemar_2024.csv')
    tables['MCNEMAR'] = mc[['other', 'reference_right_other_wrong', 'reference_wrong_other_right']].rename(
        columns={'other': 'Comparé au SVM', 'reference_right_other_wrong': 'SVM juste seul',
                 'reference_wrong_other_right': 'Autre juste seul'})
    encoding = ROOT/'results/encodage_kfold/ablation.csv'
    if encoding.is_file():
        e = pd.read_csv(encoding)
        e['variant'] = e.variant.map(lambda v: 'Référence (24)' if v.endswith('(référence)') else 'Encodées (37)')
        tables['ENCODAGE'] = e[['model', 'variant', 'cv_average_precision_mean', 'cv_average_precision_std',
                                'average_precision_2024', 'roc_auc_2024']].rename(columns={
            'model': 'Modèle', 'variant': 'Entrées', 'cv_average_precision_mean': 'AP CV',
            'cv_average_precision_std': 'Écart-type', 'average_precision_2024': 'AP 2024', 'roc_auc_2024': 'ROC 2024'})
    boost = ROOT/'results/boosting_kfold/validation_2024.csv'
    if boost.is_file():
        b = pd.read_csv(boost)
        b['ap_cv_std'] *= SAMPLE_STD
        tables['BOOST_KFOLD'] = b[['model', 'ap_cv', 'ap_cv_std', 'average_precision_2024', 'roc_auc_2024',
                                   'seuil_f1_2024', 'f1_2024']].rename(columns={
            'model': 'Modèle', 'ap_cv': 'AP CV', 'ap_cv_std': 'Écart-type', 'average_precision_2024': 'AP 2024',
            'roc_auc_2024': 'ROC 2024', 'seuil_f1_2024': 'Seuil', 'f1_2024': 'F1 2024'})
    knn = ROOT/'results/knn_acp_kfold/meilleur_par_variante.csv'
    if knn.is_file():
        k = pd.read_csv(knn)
        k['ap_cv_std'] *= SAMPLE_STD
        tables['KNN_ACP'] = k.rename(columns={
            'variante': 'Variante', 'k': 'k', 'ap_cv': 'AP CV', 'ap_cv_std': 'Écart-type', 'roc_auc_cv': 'ROC CV'})
    test = ROOT/'results/test_final_kfold/all_models.csv'
    if test.is_file():
        t = pd.read_csv(test).set_index('model')
        tables['KF_2025'] = t[list(cols)].rename(columns=cols).rename_axis('Modèle').reset_index()
    return tables


def verify_pdf(pdf):
    """Comparer chaque ligne des tableaux expérimentaux au texte réellement rendu."""
    extracted = subprocess.run(['pdftotext', '-layout', str(pdf), '-'], check=True,
                               capture_output=True, encoding='utf-8').stdout
    lines = {' '.join(line.split()) for line in extracted.splitlines()}
    tables = published_tables()
    for name, frame in tables.items():
        for row in frame.itertuples(index=False, name=None):
            line = ' '.join(format_value(value) for value in row)
            if line not in lines:
                raise ValueError(f'Ligne absente ou différente dans le PDF ({name}) : {line}')
    print(f'{len(tables)} tableaux, {sum(len(frame) for frame in tables.values())} lignes vérifiées.')


def build():
    docs = ROOT/'docs'
    source = SOURCE.read_text(encoding='utf-8')
    for image in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', source):
        if not (ROOT / image).is_file():
            raise FileNotFoundError(f'Illustration absente du rapport : {image}')
    engine = os.environ.get('PANDOC_PDF_ENGINE', 'xelatex')
    for key, frame in published_tables().items():
        # Dans le rapport : {{CLE|Légende du tableau.}}
        slot = re.compile(r'\{\{' + key + r'(?:\|([^{}]*))?\}\}')
        if not slot.search(source):
            raise ValueError(f'Tableau calculé mais absent du rapport : {key}')
        caption = slot.search(source)[1] or ''
        if engine == 'weasyprint':
            rendered = frame.to_html(index=False, float_format=format_value,
                                     classes='longue' if len(frame) > LONG_TABLE else None)
            if caption:
                rendered = re.sub(r'(<table[^>]*>)', lambda m: f'{m[1]}<caption>{caption}</caption>', rendered, count=1)
            if len(frame) <= LONG_TABLE:  # la légende et le tableau restent sur la même page
                rendered = f'<div class="tableau">{rendered}</div>'
        else:
            rendered = table(frame, caption)
        source = slot.sub(lambda _: rendered, source)
    missing = re.findall(r'\{\{\w+[^{}]*\}\}', source)
    if missing:
        raise ValueError(f'Tableaux demandés par le rapport mais non calculés : {missing}')
    with tempfile.TemporaryDirectory() as folder:
        expanded = Path(folder)/'report.md'
        if engine == 'weasyprint':
            source = source.replace(r'\newpage', '<div style="break-after:page"></div>')
            html = subprocess.run([pandoc_binary(),'--from=markdown','--to=html5','--standalone',
                                   '--mathml', '--toc', '--toc-depth=2', '--number-sections',
                                   '--css', 'docs/rapport.css'], input=source, text=True, capture_output=True, check=True)
            from weasyprint import HTML
            HTML(string=html.stdout, base_url=str(ROOT)+'/').write_pdf(OUTPUT)
            return
        expanded.write_text(source,encoding='utf-8')
        subprocess.run([pandoc_binary(),str(expanded),'--pdf-engine='+os.environ.get('PANDOC_PDF_ENGINE','xelatex'),'-o',str(OUTPUT)],
                       cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Vérifier le PDF existant avec pdftotext.')
    if parser.parse_args().verify:
        verify_pdf(OUTPUT)
    else:
        build()

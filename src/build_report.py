"""Compiler le rapport et contrôler ses tableaux à partir des résultats publiés."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import tempfile

import pandas as pd

from src.models import LOT
from src.siad03_extensions.data import ROOT

SOURCE = ROOT / 'docs/Rapport_MiniProject.md'
OUTPUT = ROOT / 'docs/Rapport_MiniProject.pdf'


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


def table(frame):
    # Tables compactes : les en-têtes et noms de modèles gardent leur largeur naturelle.
    from string import Template
    def escape(value):
        return value.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')
    rows = [list(frame.columns), *frame.itertuples(index=False, name=None)]
    body = '\n'.join(' & '.join(escape(format_value(v)) for v in row) + r' \\'
                     for row in rows)
    return Template(r"""\begin{center}\small
\begin{tabular}{$align}
\hline
$body
\hline
\end{tabular}
\end{center}""").substitute(align='l'+'r'*(len(frame.columns)-1), body=body)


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
    final = json.loads((ROOT/'results/test_final/result.json').read_text())
    columns = {'accuracy':'Acc.', 'precision':'Préc.', 'recall':'Rappel', 'f1':'F1',
               'balanced_accuracy':'Acc. éq.', 'roc_auc':'ROC', 'average_precision':'AP'}
    core = metrics.rename_axis('Modèle').reset_index()
    ablation = pd.read_csv(LOT/'ablation_train.csv').groupby('groupe',sort=False)[['f1','average_precision']].mean()
    years = json.loads((ROOT/'config/protocole.json').read_text())['cv_annees_validation']
    folds = []
    for name in metrics.index:
        search = pd.read_csv(LOT/f'{name}_cv.csv')
        selected = search.loc[search.mean_test_score.idxmax()]
        folds.append({'Modèle': name, **{str(year): selected[f'split{i}_test_score']
                      for i, year in enumerate(years)}, 'Moy.': selected.mean_test_score,
                      'Éc. type': selected.std_test_score})
    sizes = pd.read_csv(ROOT/'results/post_freeze/size_2024/learning_curves.csv')
    summary = sizes.groupby(['model', 'n_fit']).agg(
        F1=('f1', 'mean'), dispersion=('f1', 'std'), fit=('fit_seconds', 'mean'),
        predict=('predict_seconds', 'mean')).reset_index()
    summary.columns = ['Modèle', 'Lignes', 'F1', 'Éc. type', 'Ajust. (s)', 'Préd. (s)']
    diagnostic = pd.read_csv(ROOT/'results/post_freeze/kfold_train/folds.csv')
    paired = diagnostic.groupby('model')[['f1_fit','f1_check']].mean().reindex(metrics.index)
    paired['Chronologique'] = metrics.cv_f1
    paired = paired.rename(columns={'f1_fit':'KFold apprentissage', 'f1_check':'KFold validation'})
    alerts = pd.read_csv(ROOT/'results/post_freeze/alerts_2024/thresholds.csv')
    weather = pd.read_csv(ROOT/'results/post_freeze/development_profiles/erreurs_2024.csv')
    temperature = weather.loc[weather.dimension.eq('temp_max'), ['stratum', 'n', 'tp', 'fp', 'fn', 'tn']].copy()
    temperature['stratum'] = temperature.stratum.str.replace('-inf', '−∞').str.replace('inf', '+∞')
    statistics = []
    for pairing, suffix in [('Cellule et année', 'principal'), ('Cellule, année et mois', 'sensibilite_mois')]:
        effects = pd.read_csv(ROOT/f'results/audit_siad03/statistiques_{suffix}.csv').set_index('variable')
        statistics.append({'Appariement': pairing, 'Température maximale (°C)': effects.at['temp_max', 'ecart_annuel_moyen'],
                           'Humidité moyenne (points)': effects.at['rh_mean', 'ecart_annuel_moyen']})
    return {**kfold_tables(), **boosting_tables(),
        'APPARIEMENTS': pd.DataFrame(statistics),
        'TEMPERATURE': temperature.rename(columns={'stratum': 'Intervalle (°C)', 'n': 'Cellules-jours',
                                                   'tp': 'VP', 'fp': 'FP', 'fn': 'FN', 'tn': 'VN'}),
        'ALERTES': alerts[['threshold', 'tp', 'fp', 'fn', 'precision', 'recall']].rename(
            columns={'threshold': 'Seuil', 'tp': 'VP', 'fp': 'FP', 'fn': 'FN',
                     'precision': 'Précision', 'recall': 'Rappel'}),
        'KFOLD': paired.rename_axis('Modèle').reset_index(),
        'PLIS': pd.DataFrame(folds), 'TAILLES': summary,
        'SCORES': core[['Modèle',*columns]].rename(columns=columns),
        'COUTS': core[['Modèle','cv_f1','search_seconds','fit_seconds','predict_seconds']].rename(columns={
            'cv_f1':'F1 CV','search_seconds':'Recherche (s)','fit_seconds':'Ajustement (s)','predict_seconds':'Scores (s)'}),
        'CONFUSIONS': core[['Modèle','tn','fp','fn','tp']].rename(columns={'tn':'VN','fp':'FP','fn':'FN','tp':'VP'}),
        'ABLATION': ablation.rename_axis('Variables').reset_index().rename(columns={'f1':'F1 moyen','average_precision':'AP moyenne'}),
        'TEST': pd.DataFrame([{label:final[key] for key,label in columns.items()}]),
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
        tables['BOOST_KFOLD'] = b[['model', 'ap_cv', 'ap_cv_std', 'average_precision_2024', 'roc_auc_2024',
                                   'seuil_f1_2024', 'f1_2024']].rename(columns={
            'model': 'Modèle', 'ap_cv': 'AP CV', 'ap_cv_std': 'Écart-type', 'average_precision_2024': 'AP 2024',
            'roc_auc_2024': 'ROC 2024', 'seuil_f1_2024': 'Seuil', 'f1_2024': 'F1 2024'})
    knn = ROOT/'results/knn_acp_kfold/meilleur_par_variante.csv'
    if knn.is_file():
        tables['KNN_ACP'] = pd.read_csv(knn).rename(columns={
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
    source = SOURCE.read_text()
    for image in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', source):
        if not (ROOT / image).is_file():
            raise FileNotFoundError(f'Illustration absente du rapport : {image}')
    engine = os.environ.get('PANDOC_PDF_ENGINE', 'xelatex')
    for key, frame in published_tables().items():
        source = source.replace('{{'+key+'}}', frame.to_html(index=False, float_format=lambda value: f'{value:.3f}'.replace('.', ','))
                                if engine == 'weasyprint' else table(frame))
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

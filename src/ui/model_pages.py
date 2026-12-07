"""Model Arena (comparaison des modèles) et Prediction Studio (prédiction instantanée)."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.explainability.alert_levels import alert_badge
from src.optimisation import LOT
from src.ui.batch import batch_panel
from src.ui.curves import curves
from src.ui.optimisation_page import MANDATORY as KFOLD_MODELS, kfold_pipelines, optimisation
from src.ui.services import (ARTIFACTS, BATCHES, BENCH, BOOST, ROOT, SCENARIOS, _load_pipeline,
                             artifact_stamp, classify, coherent_rows, comparison, decision,
                             input_summary, pipeline, scenarios, score_measures)
from src.ui.units import INTEGERS, STEPS, french_label

TEST_KFOLD = ROOT / 'results/test_final_kfold'
FIRST_TEST = ROOT / 'results/test_final'
ALERTS = ROOT / 'results/alertes_2024_kfold'
VIEWS = ('Optimisation K-Fold (K = 5)', 'Test final 2025', 'Alertes du modèle retenu (2024)',
         'Comparaison élargie (seuil 0,50)')
DESCRIPTIONS = {
    'K-NN': 'Vote des voisins après imputation et standardisation.',
    'Random Forest': 'Agrège des arbres appris sur des tirages bootstrap.',
    'SVM': 'Sépare les classes par une marge avec noyau. Le score est calibré sur les données d’apprentissage.',
    'Zero-R': 'Prédit la classe majoritaire du train.',
    'GaussianNB': 'Combine les distributions gaussiennes des variables dans chaque classe.',
    'DecisionTree': 'Sépare les observations par une suite de seuils.',
    'LogisticRegression': 'Combine les variables par une somme pondérée.',
    'HistGradientBoosting': 'Additionne les corrections successives de petits arbres.',
    'XGBoost': 'Booste des arbres par gradient, après imputation et standardisation apprises.',
    'AdaBoost': 'Combine séquentiellement des arbres courts en repondérant les erreurs.',
}


def frozen_decision():
    """Décision gelée du lot K-Fold (commit cf9d095), seule décision officielle."""
    return json.loads((LOT / 'decision.json').read_text(encoding='utf-8'))


# --------------------------------------------------------------------------- Model Arena
def models():
    view = st.radio('Évaluation à consulter', VIEWS, horizontal=True, key='arena_cohort')
    if view == VIEWS[0]:
        optimisation()
    elif view == VIEWS[1]:
        published_result()
    elif view == VIEWS[2]:
        validation_alerts()
    else:
        extended_comparison()


def published_result():
    """Test 2025 de la décision K-Fold, lu dans le résultat publié (aucune inférence)."""
    result = json.loads((TEST_KFOLD / 'result.json').read_text(encoding='utf-8'))
    frozen = frozen_decision()
    if (result['model'], result['threshold']) != (frozen['model'], frozen['threshold']):
        raise ValueError('Le résultat publié diffère de la décision gelée.')
    st.subheader(f"{result['model']} · K-Fold · test final au seuil {result['threshold']:.2f}")
    st.caption(f"{result['n']:,} cellules-jours en 2025 · décision gelée dans le commit "
               f"{result['freeze_commit'][:7]}, avant l’ouverture de 2025 · prévalence "
               f"{result['positives'] / result['n']:.1%}")
    for col, key, title in zip(st.columns(3), ('precision', 'recall', 'f1'), ('Précision', 'Rappel', 'F1')):
        col.metric(title, f"{result[key]:.3f}")
    detected, alerts = st.columns(2)
    with detected.container(border=True):
        st.subheader('Détections retrouvées')
        st.progress(result['recall'])
        st.write(f"{result['tp']:,} retrouvées sur {result['positives']:,} jours positifs. "
                 f"{result['fn']:,} détections ont été manquées.")
    with alerts.container(border=True):
        st.subheader('Alertes émises')
        st.progress(result['precision'])
        st.write(f"{result['tp']:,} alertes correctes sur {result['tp'] + result['fp']:,}. "
                 f"{result['fp']:,} fausses alertes dans cet échantillon.")
    st.dataframe(pd.DataFrame([{'Accuracy': result['accuracy'], 'Accuracy équilibrée': result['balanced_accuracy'],
                                'F1 macro': result['f1_macro'], 'ROC-AUC': result['roc_auc'],
                                'Average Precision': result['average_precision'], 'MCC': result['mcc']}]).round(3),
                 hide_index=True, width='stretch')
    st.markdown('#### Les six modèles optimisés sur 2025')
    names = {'role': 'Rôle', 'threshold': 'Seuil 2024', 'precision': 'Précision', 'recall': 'Rappel',
             'f1': 'F1', 'f1_macro': 'F1 macro', 'roc_auc': 'ROC-AUC', 'average_precision': 'AP'}
    every = pd.read_csv(TEST_KFOLD / 'all_models.csv').set_index('model')[list(names)]
    st.dataframe(every.rename(columns=names).round(3), width='stretch')
    st.caption('Seule la ligne du modèle retenu constitue le résultat final. Les autres lignes sont '
               'descriptives : elles ont été calculées après le gel et n’ont servi à aucun choix.')
    first = json.loads((FIRST_TEST / 'result.json').read_text(encoding='utf-8'))
    with st.expander('Historique : première décision (validation chronologique)'):
        keys = ('precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'tp', 'fp')
        history = pd.DataFrame({f"Première décision ({first['freeze_commit'][:7]})": [first[k] for k in keys],
                                f"Décision K-Fold ({result['freeze_commit'][:7]})": [result[k] for k in keys]},
                               index=['Précision', 'Rappel', 'F1', 'ROC-AUC', 'Average Precision',
                                      'Détections retrouvées', 'Fausses alertes'])
        st.dataframe(history.round(3), width='stretch')
        st.caption('La première décision (SVM linéaire, cinq plis chronologiques et grilles réduites) a été '
                   'remplacée par l’optimisation K-Fold. Les deux résultats restent publiés.')


def validation_alerts():
    thresholds = pd.read_csv(ALERTS / 'thresholds.csv')
    months = pd.read_csv(ALERTS / 'months.csv')
    bins = pd.read_csv(ALERTS / 'reliability.csv')
    frozen = frozen_decision()
    row = thresholds.set_index('threshold').loc[frozen['threshold']]
    st.subheader('Combien de fausses alertes pour une détection retrouvée ?')
    st.write(f"{frozen['model']} · K-Fold au seuil retenu de {frozen['threshold']:.2f} : "
             f"{int(row.tp)} des {int(row.positives)} détections retrouvées et "
             f"{int(row.fp)} fausses alertes sur {int(row.n)} cellules-jours de validation 2024.")
    names = {'threshold': 'Seuil', 'tp': 'Détections retrouvées', 'fp': 'Fausses alertes',
             'fn': 'Détections manquées', 'precision': 'Précision', 'recall': 'Rappel', 'f1': 'F1'}
    st.dataframe(thresholds[list(names)].rename(columns=names), hide_index=True, width='stretch')
    st.caption('Les seuils du protocole sont comparés sur la même saison. Les effectifs permettent de '
               'discuter le coût d’une fausse alerte face à une détection manquée.')
    with st.expander('Erreurs par mois au seuil retenu'):
        st.dataframe(months[['month', 'n', 'positives', 'tp', 'fp', 'fn']].rename(
            columns={**names, 'month': 'Mois', 'n': 'Cellules-jours', 'positives': 'Positifs'}),
            hide_index=True, width='stretch')
    with st.expander('Fiabilité du score sur l’échantillon de validation'):
        st.dataframe(bins.rename(columns={'bin': 'Intervalle du score', 'n': 'Effectif',
                                          'predicted': 'Score moyen', 'observed': 'Fraction positive'}),
                     hide_index=True, width='stretch')
        st.caption('Comparer le score moyen et la fraction positive dans chaque tranche occupée. '
                   'Les petits effectifs rendent ces fractions instables.')


def extended_comparison():
    """Premier benchmark chronologique, extensions et boosting, tous au seuil 0,50."""
    st.info('Cette vue réunit le premier benchmark chronologique (cinq plis 2019–2023, grilles réduites), '
            'les extensions LogisticRegression et HistGradientBoosting, et le lot complémentaire '
            'XGBoost/AdaBoost. Tous sont lus sur 2024 au seuil 0,50. La décision officielle vient de '
            'l’optimisation K-Fold (premier onglet).')
    table = comparison()
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'balanced_accuracy', 'roc_auc', 'average_precision']
    ranking, profile = st.columns([1.4, 1])
    with ranking:
        st.subheader('Classement des modèles')
        metric = st.selectbox('Comparer par', metrics, index=6, key='arena_extended_metric')
        ordered = table.sort_values(metric, ascending=False)
        st.dataframe(ordered[[metric]], column_config={
            metric: st.column_config.ProgressColumn(metric, min_value=0, max_value=1, format='%.3f')
        }, width='stretch')
    with profile:
        st.subheader('En tête du classement')
        leaders = ordered.index[ordered[metric].eq(ordered[metric].max())]
        st.metric(', '.join(leaders), f'{ordered[metric].max():.3f}')
        st.caption('Le rappel mesure la part de détections retrouvées. La précision mesure la part '
                   'd’alertes correctes. AP résume la courbe précision-rappel.')
    with st.expander('Origine des résultats'):
        origin = {BENCH: 'Extensions SIAD03', BOOST: 'Lot complémentaire IASD17'}
        rows = [{'Classifieur': name, 'Lot': origin.get(BATCHES[name], 'Premier benchmark chronologique'),
                 'Fichier': str((BATCHES[name] / 'metrics.csv').relative_to(ROOT))} for name in table.index]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    with st.expander('Table complète des métriques'):
        st.dataframe(table[metrics].round(3), width='stretch')
    st.divider()
    name = st.selectbox('Inspecter un modèle', table.index, key='arena_extended_model')
    st.write(DESCRIPTIONS[name])
    row = table.loc[name]
    counts = pd.DataFrame([[row.tn, row.fp], [row.fn, row.tp]], dtype=int,
                          index=['Réel 0', 'Réel 1'], columns=['Prédit 0', 'Prédit 1'])
    st.table(counts)
    st.dataframe(counts.div(counts.sum(axis=1), axis=0).round(3), width='stretch')
    st.caption('Matrice normalisée par ligne : part des décisions prises pour chaque classe réelle '
               '(rappel en ligne 1, spécificité en ligne 0).')
    curves(name)
    if ARTIFACTS[name].is_file():
        model = pipeline(name)
        estimator = model.steps[-1][1] if hasattr(model, 'steps') else model
        with st.expander('Hyperparamètres utilisés'):
            st.json(estimator.get_params(deep=False), expanded=False)
    first = decision()
    st.caption(f"Première décision de ce benchmark : {first['model']} au seuil {first['threshold']:.2f}, "
               "remplacée par la décision K-Fold.")


# --------------------------------------------------------------------- Prediction Studio
def studio_pipelines(history=False):
    """Pipelines proposés : décision gelée d’abord, puis lot K-Fold, boosting et, sur demande, historique."""
    tuned = kfold_pipelines()
    frozen = f"{frozen_decision()['model']} · K-Fold" if tuned else None
    options = {}
    for name in sorted(tuned, key=lambda n: (n != frozen, KFOLD_MODELS.index(n.removesuffix(' · K-Fold')))):
        path, threshold = tuned[name]
        options[name] = (path, float(threshold), 'K-Fold')
    for name, path in ARTIFACTS.items():
        if not path.is_file():
            continue
        if BATCHES[name] == BOOST:
            options[name] = (path, .5, 'Boosting complémentaire')
        elif history:
            first = decision()
            threshold = first['threshold'] if first['model'] == name else .5
            options[name] = (path, float(threshold), 'Premier benchmark')
    return options


def _label(name, frozen, family):
    if name == frozen:
        return f'{name} (décision gelée, recommandé)'
    return name if family == 'K-Fold' else f'{name} · {family.lower()}'


def apply_scenario(features):
    choice = st.session_state.get('studio_scenario')
    if choice in SCENARIOS:
        for key, value in scenarios(tuple(features))[choice].items():
            st.session_state['studio_input_' + key] = int(value) if key in INTEGERS else float(value)


def _input(container, key, limits, slider):
    if 'studio_input_' + key not in st.session_state:
        initial = limits.initial
        st.session_state['studio_input_' + key] = int(initial) if key in INTEGERS else float(initial)
    if key in INTEGERS:
        params = dict(min_value=int(limits.minimum), max_value=int(limits.maximum), step=1)
    else:
        step, fmt = STEPS.get(key, (0.01, '%.2f'))
        params = dict(min_value=float(limits.minimum), max_value=float(limits.maximum), step=step, format=fmt)
    widget = container.slider if slider else container.number_input
    return widget(french_label(key), key='studio_input_' + key, **params)


def _influential(features, count=8):
    """Variables les plus influentes du modèle gelé (importance par permutation 2024)."""
    path = ROOT / 'results/interpretation/permutation_SVM.csv'
    ranked = pd.read_csv(path).variable.tolist() if path.is_file() else []
    return [key for key in ranked if key in features][:count]


@st.cache_data(show_spinner=False)
def _published_metrics(name):
    """Performances publiées du pipeline choisi, pour situer la confiance d’un score."""
    base = name.removesuffix(' · K-Fold')
    if name.endswith(' · K-Fold') and (TEST_KFOLD / 'all_models.csv').is_file():
        row = pd.read_csv(TEST_KFOLD / 'all_models.csv').set_index('model').loc[base]
        return (f"Sur le test 2025, au seuil {row.threshold:.2f}, ce pipeline retrouve {row.recall:.1%} des "
                f"détections avec une précision de {row.precision:.1%} (ROC-AUC {row.roc_auc:.3f}).")
    row = comparison().loc[base]
    return (f"Sur la validation 2024, au seuil 0,50, ce pipeline retrouve {row.recall:.1%} des détections "
            f"avec une précision de {row.precision:.1%} (ROC-AUC {row.roc_auc:.3f}).")


def prediction():
    history = st.checkbox('Inclure les pipelines du premier benchmark', key='studio_history')
    options = studio_pipelines(history)
    if not options:
        st.warning('Aucun pipeline compatible disponible.')
        return
    tuned_frozen = f"{frozen_decision()['model']} · K-Fold"
    if st.session_state.get('studio_model') not in options:
        st.session_state['studio_model'] = next(iter(options))
    name = st.selectbox('Pipeline', list(options), key='studio_model',
                        format_func=lambda n: _label(n, tuned_frozen, options[n][2]))
    path, threshold, family = options[name]
    model = _load_pipeline(path, artifact_stamp(path))
    if family == 'K-Fold':
        st.caption(f'Seuil de classification : {threshold:.2f}, fixé sur la validation 2024 (F1 maximal) '
                   'pour ce pipeline optimisé par K-Fold. Les comparaisons élargies utilisent 0,50.')
    else:
        st.caption(f'Seuil de classification : {threshold:.2f}. Les comparaisons élargies utilisent 0,50.')
    features = list(model.feature_names_in_)
    summary = input_summary(tuple(features))
    mode = st.radio('Mode de saisie', ['Observation individuelle', 'Fichier CSV'], horizontal=True,
                    key='studio_mode')
    if mode == 'Fichier CSV':
        batch_panel(name, model, threshold, summary)
        return
    result = st.container(border=True)
    st.radio('Partir d’une observation réelle du train', ['Saisie libre', *SCENARIOS], horizontal=True,
             key='studio_scenario', on_change=apply_scenario, args=(features,),
             help='Remplit les 24 mesures avec une cellule-jour réelle de 2012–2023 ; '
                  'chaque mesure reste ensuite modifiable.')
    top = _influential(features)
    values = {}
    st.subheader('Variables les plus influentes')
    st.caption('Ordre de l’importance par permutation du modèle retenu (validation 2024). '
               'La probabilité se met à jour à chaque modification.')
    columns = st.columns(2)
    for i, key in enumerate(top):
        values[key] = _input(columns[i % 2], key, summary.loc[key], slider=True)
    rest = [key for key in features if key not in top]
    groups = {'Météo du jour': features[:9], 'Historique météo': features[9:14],
              'Indices de feu': features[14:20], 'Végétation et saison': features[20:]}
    for title, keys in groups.items():
        keys = [key for key in keys if key in rest]
        if not keys:
            continue
        with st.expander(f'{title} · {len(keys)} mesures'):
            columns = st.columns(2)
            for i, key in enumerate(keys):
                values[key] = _input(columns[i % 2], key, summary.loc[key], slider=False)
    values = {key: values[key] for key in features}
    with result:
        _render_result(model, name, threshold, values, features)
    if st.toggle('Comparer les six modèles optimisés pour ces mesures', key='studio_compare'):
        _compare_models(values)
    if st.toggle('Sensibilité de la probabilité à une variable', key='studio_sensitivity'):
        _sensitivity(model, name, threshold, values, features, summary)


def _render_result(model, name, threshold, values, features):
    st.subheader('Résultat instantané')
    try:
        label, score = classify(model, values, threshold)
    except ValueError as error:
        st.session_state.pop('last_prediction', None)
        st.error(str(error))
        return
    st.session_state.last_prediction = ((name, threshold, tuple(values.items())), label, score)
    left, right = st.columns([1, 1.3])
    left.metric('Classe estimée', '1 · Avec détection' if label else '0 · Sans détection')
    if score is not None:
        left.metric('Probabilité de détection', f'{score:.1%}')
        with right:
            st.progress(score, text=f'Probabilité du modèle · classe 1 · {score:.1%}')
            st.markdown(alert_badge(score), unsafe_allow_html=True)
            st.caption(f'La classe 1 est attribuée dès {threshold:.2f} pour {name}. '
                       'Les tranches de score sont des repères de lecture.')
            st.caption(_published_metrics(name))
    st.caption('Le score estime la classe d’une cellule-jour dans cet échantillon. Les jours sans détection '
               'ont été sélectionnés et la météo inclut la journée observée : ce n’est pas un risque futur '
               'sur le territoire. Une explication SHAP de cette saisie est disponible dans Explainability.')


@st.cache_resource(show_spinner='Chargement des six pipelines optimisés…')
def _kfold_models():
    return {name: (_load_pipeline(path, artifact_stamp(path)), float(threshold))
            for name, (path, threshold) in kfold_pipelines().items()}


def _compare_models(values):
    rows = []
    for name, (model, threshold) in _kfold_models().items():
        label, score = classify(model, values, threshold)
        rows.append({'Modèle': name, 'Probabilité classe 1': score, 'Seuil 2024': threshold,
                     'Classe': label})
    table = pd.DataFrame(rows).sort_values('Probabilité classe 1', ascending=False)
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        'Probabilité classe 1': st.column_config.ProgressColumn(min_value=0, max_value=1, format='%.3f'),
        'Seuil 2024': st.column_config.NumberColumn(format='%.2f')})
    st.caption('Chaque modèle applique son propre seuil, fixé sur 2024. Des probabilités différentes pour '
               'les mêmes mesures traduisent des frontières de décision différentes, pas une erreur.')


def _sensitivity(model, name, threshold, values, features, summary):
    variable = st.selectbox('Variable à faire varier', features, key='studio_sensitivity_var',
                            format_func=french_label)
    low, high = float(summary.loc[variable, 'minimum']), float(summary.loc[variable, 'maximum'])
    grid = np.unique(np.linspace(low, high, 41).round(0 if variable in INTEGERS else 3))
    frame = pd.DataFrame([values] * len(grid))[features]
    frame[variable] = grid
    keep = coherent_rows(frame)
    if not keep.any():
        st.info('Aucune valeur de cette variable n’est cohérente avec les autres mesures saisies.')
        return
    _, scores = score_measures(model, frame[keep], threshold)
    if scores is None:
        st.info('Ce pipeline ne fournit pas de probabilité.')
        return
    curve = pd.DataFrame({'valeur': frame.loc[keep, variable], 'probabilité': scores})
    line = alt.Chart(curve).mark_line(color='#22D3EE').encode(
        x=alt.X('valeur:Q', title=french_label(variable)),
        y=alt.Y('probabilité:Q', title='Probabilité de détection', scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip('valeur:Q', format='.2f'), alt.Tooltip('probabilité:Q', format='.3f')])
    rule = alt.Chart(pd.DataFrame({'seuil': [threshold]})).mark_rule(color='#FF654D', strokeDash=[6, 4]).encode(
        y='seuil:Q')
    point = alt.Chart(pd.DataFrame({'valeur': [values[variable]]})).mark_rule(color='#A99DFF').encode(x='valeur:Q')
    st.altair_chart((line + rule + point).properties(height=280), width='stretch')
    dropped = int((~keep).sum())
    st.caption(f'Les autres mesures restent fixées. Pointillé rouge : seuil {threshold:.2f} ; trait violet : '
               'valeur saisie.' + (f' {dropped} valeurs physiquement incohérentes avec les autres mesures '
                                   'sont omises.' if dropped else ''))

"""Pages « Découvertes » et « Équipe » : synthèse lue dans les résultats versionnés."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.optimisation import LOT
from src.ui.services import ROOT, training
from src.ui.units import french_label

TEST = ROOT / 'results/test_final_kfold/result.json'
ALERTS = ROOT / 'results/alertes_2024_kfold/thresholds.csv'
IMPORTANCE = ROOT / 'results/interpretation/permutation_SVM.csv'
TEAM = ROOT / 'docs/equipe.json'
MONTHS = ('Janv.', 'Févr.', 'Mars', 'Avr.', 'Mai', 'Juin', 'Juil.', 'Août', 'Sept.', 'Oct.', 'Nov.', 'Déc.')


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@st.cache_data
def monthly_share():
    data = training()
    month = pd.to_datetime(data.date).dt.month
    table = data.groupby(month).label.agg(['mean', 'size']).reindex(range(1, 13))
    return table.assign(mois=[MONTHS[m - 1] for m in table.index]).rename(
        columns={'mean': 'part', 'size': 'n'})


def kfold_table():
    cv = pd.read_csv(LOT / 'cv_summary.csv')
    cv = cv[cv.stage.eq('optimisé')].set_index('model')
    val = pd.read_csv(LOT / 'validation_2024.csv')
    val = val[val.stage.eq('optimisé') & val.operating_point.eq('seuil F1 2024')].set_index('model')
    return pd.DataFrame({
        'AP K-Fold (moyenne ± écart type)': [f'{m:.3f} ± {s:.3f}' for m, s in zip(
            cv.cv_average_precision_mean, cv.cv_average_precision_std)],
        'AP validation 2024': val.average_precision.reindex(cv.index).round(3),
        'Seuil F1 2024': val.threshold.reindex(cv.index),
        'F1 2024': val.f1.reindex(cv.index).round(3),
    }, index=cv.index).rename_axis('Modèle')


def findings():
    decision = _read_json(LOT / 'decision.json')
    result = _read_json(TEST)
    train = training()
    share = train.label.mean()
    st.subheader('Cinq constats à retenir')
    data_col, season_col = st.columns([1, 1.6])
    with data_col:
        st.markdown('**1 · Une cible déséquilibrée**')
        st.metric('Cellules-jours d’entraînement (2012–2023)', f'{len(train):,}'.replace(',', ' '))
        st.progress(float(share), text=f'{share:.1%} avec au moins une détection')
        st.caption('Ce déséquilibre explique le choix de l’Average Precision (AP) comme critère de sélection '
                   'plutôt que l’exactitude, qui récompenserait un modèle prédisant toujours « 0 ».')
    with season_col:
        st.markdown('**2 · Une saisonnalité marquée**')
        months = monthly_share()
        chart = alt.Chart(months.reset_index(drop=True)).mark_bar(color='#FF654D').encode(
            x=alt.X('mois:N', sort=list(MONTHS), title=None),
            y=alt.Y('part:Q', title='Part avec détection', axis=alt.Axis(format='%')),
            tooltip=[alt.Tooltip('mois:N', title='Mois'), alt.Tooltip('part:Q', format='.1%', title='Part'),
                     alt.Tooltip('n:Q', title='Effectif')])
        st.altair_chart(chart, use_container_width=True)
        peak = months.part.idxmax()
        st.caption(f'Le pic est atteint en {MONTHS[peak - 1].lower()} ({months.part.max():.1%}). '
                   'Le mois et le jour de l’année portent une information réelle.')
    st.markdown('**3 · Le choix du modèle sans regarder 2025**')
    st.dataframe(kfold_table(), use_container_width=True)
    st.caption(f'Règle figée avant le test : {decision["rule"]} Modèle retenu : {decision["model"]}, '
               f'seuil {decision["threshold"]:.2f}. La validation croisée groupe les années (K = 5).')
    st.markdown('**4 · Un résultat 2025 utile mais modeste**')
    base = result['positives'] / result['n']
    cols = st.columns(5)
    for col, (label, key) in zip(cols, (('Précision', 'precision'), ('Rappel', 'recall'), ('F1', 'f1'),
                                         ('ROC-AUC', 'roc_auc'), ('AP', 'average_precision'))):
        col.metric(label, f'{result[key]:.3f}')
    st.caption(f'Le test 2025 compte {result["n"]:,} cellules-jours dont {base:.1%} positives : un classifieur '
               f'aléatoire aurait une AP de {base:.3f}. Le modèle retrouve {result["tp"]:,} détections sur '
               f'{result["positives"]:,}, au prix de {result["fp"]:,} fausses alertes.'.replace(',', ' '))
    st.markdown('**5 · La météo du jour domine**')
    importance = pd.read_csv(IMPORTANCE).head(8).assign(
        Variable=lambda t: t.variable.map(french_label))
    bars = alt.Chart(importance).mark_bar(color='#7765F5').encode(
        x=alt.X('ap_drop_mean:Q', title='Baisse d’AP quand la variable est permutée (validation 2024)'),
        y=alt.Y('Variable:N', sort='-x', title=None),
        tooltip=['Variable', alt.Tooltip('ap_drop_mean:Q', format='.4f', title='Baisse moyenne'),
                 alt.Tooltip('ap_drop_std:Q', format='.4f', title='Écart type')])
    st.altair_chart(bars, use_container_width=True)
    alerts = pd.read_csv(ALERTS).set_index('threshold').loc[decision['threshold']]
    st.caption(f'Température, vent et sécheresse profonde (DC) expliquent l’essentiel du signal. Sur 2024, '
               f'le seuil {decision["threshold"]:.2f} déclenche {int(alerts.tp + alerts.fp):,} alertes pour '
               f'{int(alerts.tp):,} détections retrouvées.'.replace(',', ' '))
    with st.expander('Limites à garder en tête'):
        st.markdown('- Une détection satellite n’est pas un incendie confirmé ; une absence de détection n’est pas une absence de feu.\n'
                    '- L’échantillon est stratifié : les taux ne sont pas ceux de tout le territoire.\n'
                    '- Le test 2025 a été ouvert deux fois au cours du projet ; les deux résultats sont publiés.\n'
                    '- L’outil sert l’analyse rétrospective et ne remplace pas un système d’alerte officiel.')


def team():
    data = _read_json(TEAM)
    st.subheader('Rôles')
    st.caption('Seuls les codes étudiants sont publiés. Chaque contribution se vérifie dans l’historique Git.')
    st.dataframe(pd.DataFrame(data['roles']).rename(columns={'code': 'Membre', 'role': 'Responsabilités'}),
                 hide_index=True, use_container_width=True)
    st.subheader('Matrice des contributions')
    matrix = pd.DataFrame(data['matrix'], columns=['Tâche', *data['members']])
    st.dataframe(matrix, hide_index=True, use_container_width=True)
    st.caption('● responsable principal · ○ contribution.')

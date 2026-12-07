"""Entrée Streamlit du projet collectif."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ui.pages import overview, explore, statistics, methodology
from src.ui.geography import geography
from src.ui.model_pages import models, prediction
from src.ui.insights import findings, team

from src.ui.shell import heading, navigation

st.set_page_config(page_title='Wildfire Atlas · Algérie', page_icon='🌐', layout='wide')
pages = {'Accueil': overview, 'Exploration': explore, 'Carte': geography,
         'Modèles': models, 'Prédiction': prediction,
         'Méthodologie': methodology, 'Découvertes': findings, 'Équipe': team}
# Conserver les filtres des espaces momentanément démontés par Streamlit.
for key in list(st.session_state):
    if key.startswith(('eda_', 'range_', 'map_', 'studio_', 'arena_', 'shap_')):
        st.session_state[key] = st.session_state[key]
page = navigation()
heading(page)
try:
    if page == 'Explicabilité':
        from src.ui.shap_page import explainability
        explainability()
    elif page == 'Méthodologie':
        protocol, analysis, tests = st.tabs(['Protocole et qualité', 'Analyses appariées',
                                             'Tests statistiques'])
        with protocol:
            methodology()
        with analysis:
            statistics()
        with tests:
            from src.ui.optimisation_page import statistical_tests
            statistical_tests()
    else:
        pages[page]()
except (OSError, ValueError, KeyError) as error:
    st.error(f'Impossible d’afficher le résultat. {error}')

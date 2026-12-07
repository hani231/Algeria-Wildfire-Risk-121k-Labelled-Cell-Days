"""Données et pipelines versionnés pour l'interface SIAD03."""
import json
import warnings
from pickle import UnpicklingError
from sklearn.exceptions import InconsistentVersionWarning
from src.models import CONFIG, LOT, MANDATORY
from src.data_quality import coherence_counts
from src.model_artifacts import artifact_stamp, load_pipeline
import numpy as np
import pandas as pd
import streamlit as st
from src.siad03_extensions.data import ROOT, load_development
from src.siad03_nb.contract import validate_protocol

BENCH = ROOT / 'results/siad03_extensions/benchmark'
BOOST = ROOT / 'results/boosting/benchmark'
BATCHES = {name: LOT for name in ('GaussianNB', *MANDATORY)}
BATCHES.update({name: BENCH for name in ('LogisticRegression', 'HistGradientBoosting')})
BATCHES.update({name: BOOST for name in ('XGBoost', 'AdaBoost')})
ARTIFACTS = {name: folder/(name + '.joblib') for name, folder in BATCHES.items()}


def decision():
    return json.loads((LOT/'decision.json').read_text())


@st.cache_data(show_spinner='Chargement des observations d’entraînement…')
def training():
    return load_development(protocol=CONFIG)[0]


@st.cache_data
def comparison():
    tables = []
    for folder in dict.fromkeys(BATCHES.values()):
        table = pd.read_csv(folder/'metrics.csv')
        tables.append(table.loc[table.model.map(BATCHES).eq(folder)])
    return pd.concat(tables, ignore_index=True).set_index('model')


def pipeline(name):
    path = ARTIFACTS[name]
    return _load_pipeline(path, artifact_stamp(path))


@st.cache_resource(show_spinner='Lecture du pipeline sauvegardé…')
def _load_pipeline(path, modified):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            model = load_pipeline(path)
    except (InconsistentVersionWarning, EOFError, UnpicklingError, ImportError, AttributeError, KeyError) as error:
        raise ValueError(f'Artefact incompatible ou illisible ({path.name}) : {error}') from error
    except Exception as error:  # erreur native XGBoost lors du chargement du JSON
        raise ValueError(f'Artefact incompatible ou illisible ({path.name}) : {error}') from error
    protocol = validate_protocol(json.loads(CONFIG.read_text()))
    if list(getattr(model, 'feature_names_in_', [])) != protocol['features']:
        raise ValueError('Le schéma du modèle diffère du protocole.')
    if set(getattr(model, 'classes_', [])) != {0, 1} or not callable(getattr(model, 'predict', None)):
        raise ValueError('Pipeline incompatible avec la classification binaire.')
    return model


def classify(model, values, threshold=0.5):
    columns = list(model.feature_names_in_)
    if set(values) != set(columns):
        raise ValueError('Entrées incomplètes ou inattendues.')
    frame = pd.DataFrame([values], columns=columns)
    labels, scores = classify_rows(model, frame, threshold)
    return int(labels[0]), None if scores is None else float(scores[0])


def validate_measures(frame, columns, *, allow_missing=False):
    """Normaliser les mesures dans l’ordre du pipeline avant toute inférence."""
    if frame.empty:
        raise ValueError('Le fichier ne contient aucune observation.')
    if not frame.columns.is_unique or set(frame.columns) != set(columns):
        raise ValueError('Entrées incomplètes, dupliquées ou inattendues.')
    try:
        frame = frame[list(columns)]
        frame = frame.mask(frame.eq('')).astype(float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Chaque mesure doit être numérique.') from error
    if np.isinf(frame.to_numpy()).any():
        raise ValueError('Les valeurs infinies sont interdites.')
    if frame.isna().all(axis=1).any():
        raise ValueError('Une observation entière est manquante.')
    if not allow_missing and frame.isna().any().any():
        raise ValueError('Chaque mesure doit être renseignée.')
    violations = [key.replace('_', ' ') for key, count in coherence_counts(frame).items() if count]
    if violations:
        raise ValueError('Mesures physiquement incohérentes : ' + ', '.join(violations))
    for key in ('doy', 'ndvi_stale_days', 'days_since_rain_1mm'):
        if frame[key].dropna().mod(1).ne(0).any():
            raise ValueError(f'{key} doit être un nombre entier de jours.')
    if not frame.doy.dropna().between(1, 366).all():
        raise ValueError('Le jour de l’année doit être compris entre 1 et 366.')
    return frame


def score_measures(model, values, threshold):
    """Classifier un tableau numérique déjà contrôlé, avec l’indice réel de la classe 1."""
    if not hasattr(model, 'predict_proba'):
        return model.predict(values), None
    scores = model.predict_proba(values)[:, list(model.classes_).index(1)]
    return (scores >= threshold).astype(int), scores


def classify_rows(model, frame, threshold):
    return score_measures(model, validate_measures(frame, model.feature_names_in_), threshold)


def representative(rows, features):
    """Observation réelle la plus proche de la médiane de chaque mesure (écarts réduits).

    Une ligne réelle du train respecte les contrôles physiques, ce que ne garantit pas
    une combinaison de médianes calculées variable par variable.
    """
    complete = rows[list(features)].dropna()
    if complete.empty:
        raise ValueError('Aucune observation complète pour initialiser les mesures du formulaire.')
    scale = complete.std().replace(0, 1)
    distance = ((complete - complete.median()) / scale).pow(2).sum(axis=1)
    return complete.loc[distance.idxmin()]


@st.cache_data
def input_summary(features):
    data = training()[list(features)]
    return pd.DataFrame({'initial': representative(data, features), 'minimum': data.min(),
                         'maximum': data.max()})


SCENARIOS = ('Observation médiane du train', 'Jour typique avec détection', 'Jour typique sans détection')


@st.cache_data
def scenarios(features):
    """Trois observations réelles du train 2012–2023 pour démarrer une saisie."""
    data = training()
    return {SCENARIOS[0]: representative(data, features),
            SCENARIOS[1]: representative(data[data.label.eq(1)], features),
            SCENARIOS[2]: representative(data[data.label.eq(0)], features)}


def coherent_rows(frame):
    """Masque des lignes sans incohérence physique (mêmes règles que le nettoyage)."""
    return pd.Series([not any(coherence_counts(frame.iloc[[i]]).values()) for i in range(len(frame))],
                     index=frame.index)

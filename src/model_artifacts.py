"""Sérialisation portable des pipelines, notamment XGBoost.

Le pickle d'un ``Booster`` XGBoost embarque l'état de son générateur aléatoire,
dont le format texte diffère entre Linux et Windows (dmlc/xgboost#12459).
Le booster est donc écrit en JSON et le pipeline joblib est sauvegardé sans
booster, puis rechargé avec ce JSON.
"""
from pathlib import Path

import joblib


def sidecar(path):
    """Fichier JSON portable associé à un pipeline XGBoost."""
    return Path(path).with_suffix('.json')


def save_pipeline(model, path):
    """Écrire un pipeline en préservant la portabilité de XGBoost."""
    path = Path(path)
    classifier = getattr(model, 'named_steps', {}).get('classifieur')
    try:
        from xgboost import XGBClassifier
    except ImportError:  # xgboost absent : le pipeline ne peut pas en contenir.
        XGBClassifier = ()
    if isinstance(classifier, XGBClassifier):
        booster = classifier.get_booster()
        booster.save_model(sidecar(path))
        classifier._Booster = None
        try:
            joblib.dump(model, path)
        finally:
            classifier._Booster = booster
    else:
        joblib.dump(model, path)


def load_pipeline(path):
    """Lire un pipeline et rattacher le booster JSON s'il existe."""
    path = Path(path)
    model = joblib.load(path)
    side = sidecar(path)
    if side.is_file():
        classifier = getattr(model, 'named_steps', {}).get('classifieur')
        if classifier is not None and hasattr(classifier, 'load_model'):
            from xgboost import Booster
            classifier._Booster = Booster()
            classifier.load_model(side)
    return model


def artifact_stamp(path):
    """Empreinte de cache couvrant le joblib et son éventuel JSON."""
    path = Path(path)
    stamps = [path.stat().st_mtime_ns]
    side = sidecar(path)
    if side.is_file():
        stamps.append(side.stat().st_mtime_ns)
    return tuple(stamps)

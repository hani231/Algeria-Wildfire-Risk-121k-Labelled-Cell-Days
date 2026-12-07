"""Unités établies dans docs/dictionnaire_colonnes.md."""
UNITS = {
    **dict.fromkeys(('temp_min', 'temp_max', 'temp_mean', 'temp_max_7d_mean'), '°C'),
    **dict.fromkeys(('wind_mean', 'wind_max'), 'km/h'),
    **dict.fromkeys(('precip_sum', 'precip_7d', 'precip_30d'), 'mm'),
    'vpd_max': 'kPa',
    'rh_min': '%', 'rh_mean': '%', 'rh_min_7d_mean': '%',
    'days_since_rain_1mm': 'jours', 'ndvi_stale_days': 'jours',
    'doy': 'jour de l’année', 'ndvi': 'sans unité', 'ndvi_change_32d': 'sans unité',
    **dict.fromkeys(('ffmc', 'dmc', 'dc', 'isi', 'bui', 'fwi'), 'indice'),
}


NAMES = {
    'temp_max': 'Température maximale', 'temp_min': 'Température minimale',
    'temp_mean': 'Température moyenne', 'rh_min': 'Humidité relative minimale',
    'rh_mean': 'Humidité relative moyenne', 'wind_max': 'Vent maximal', 'wind_mean': 'Vent moyen',
    'precip_sum': 'Pluie du jour', 'vpd_max': 'Déficit de pression de vapeur maximal',
    'precip_7d': 'Pluie cumulée sur 7 jours', 'precip_30d': 'Pluie cumulée sur 30 jours',
    'days_since_rain_1mm': 'Jours depuis une pluie d’au moins 1 mm',
    'temp_max_7d_mean': 'Température maximale moyenne sur 7 jours',
    'rh_min_7d_mean': 'Humidité minimale moyenne sur 7 jours',
    'ffmc': 'FFMC · humidité des combustibles fins', 'dmc': 'DMC · humidité de l’humus',
    'dc': 'DC · sécheresse profonde', 'isi': 'ISI · propagation initiale',
    'bui': 'BUI · combustible disponible', 'fwi': 'FWI · indice forêt-météo',
    'ndvi': 'NDVI · verdure de la végétation', 'ndvi_change_32d': 'Variation du NDVI sur 32 jours',
    'ndvi_stale_days': 'Âge du composite NDVI', 'doy': 'Jour de l’année',
}
# Pas de décimales inutiles dans le formulaire : (pas, format d'affichage) par variable.
STEPS = {
    **dict.fromkeys(('temp_min', 'temp_max', 'temp_mean', 'temp_max_7d_mean', 'rh_min_7d_mean',
                     'wind_mean', 'wind_max', 'precip_sum', 'precip_7d', 'precip_30d',
                     'ffmc', 'dmc', 'dc', 'isi', 'bui', 'fwi'), (0.1, '%.1f')),
    **dict.fromkeys(('rh_min', 'rh_mean'), (1.0, '%.0f')),
    'vpd_max': (0.01, '%.2f'), 'ndvi': (0.01, '%.3f'), 'ndvi_change_32d': (0.001, '%.3f'),
}
INTEGERS = ('doy', 'ndvi_stale_days', 'days_since_rain_1mm')


def measure_label(name):
    return f"{name} ({UNITS.get(name, 'unité source à confirmer')})"


def french_label(name):
    """Libellé lisible avec l’unité, pour le formulaire de prédiction."""
    unit = UNITS.get(name)
    title = NAMES.get(name, name)
    return title if unit in (None, 'indice', 'sans unité', 'jour de l’année') else f'{title} ({unit})'

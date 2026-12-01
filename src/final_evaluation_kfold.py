"""Évaluation unique sur 2025 de la décision gelée du lot K-Fold.

Garde-fous (identiques à ``src.final_evaluation``) :

* ``results/optimisation_kfold/decision.json`` doit être enregistré dans Git
  (commit de gel) avant l'ouverture du test ;
* l'empreinte du pipeline, du protocole et du dataset doit correspondre ;
* aucune variante n'est réajustée après lecture de 2025.

Les six modèles optimisés sont aussi évalués sur 2025 à leur seuil 2024. Ces
lignes sont descriptives : la décision est déjà figée et n'est pas revue.
"""
import argparse
import json
import subprocess
from pathlib import Path

import joblib
import pandas as pd

from src.cleaning_guide import clean_data
from src.optimisation import CONFIG, LOT, _digest, extended_metrics, positive_scores
from src.siad03_extensions.data import ROOT, new_output, write_json
from src.siad03_nb.contract import validate_protocol


def committed_decision():
    path = LOT / 'decision.json'
    relative = path.relative_to(ROOT).as_posix()
    committed = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'HEAD:{relative}'])
    if committed != path.read_bytes():
        raise ValueError('La décision doit être enregistrée dans Git avant le test.')
    freeze = subprocess.check_output(['git', '-C', str(ROOT), 'log', '-1', '--format=%H', '--', relative],
                                     text=True).strip()
    return json.loads(committed), freeze


def evaluate(output):
    decision, freeze = committed_decision()
    manifest = json.loads((LOT / 'manifest.json').read_text(encoding='utf-8'))
    cfg = validate_protocol(json.loads(CONFIG.read_text(encoding='utf-8')))
    data = ROOT / 'data/raw/dataset.csv'
    artifact = LOT / f"{decision['model']}.joblib"
    if (decision['refit'] or _digest(artifact) != decision['sha256']
            or _digest(CONFIG) != decision['config_sha256'] or _digest(data) != decision['raw_sha256']):
        raise ValueError('Le gel du modèle, du dataset ou du protocole a changé.')
    raw = pd.read_csv(data)
    mask = raw.split.eq('test')
    if not mask.equals(raw.year.eq(2025)):
        raise ValueError('Partition finale invalide.')
    test, _ = clean_data(raw.loc[mask])
    features = cfg['features']
    out = new_output(output)
    predictions = test[['date', 'cell_id', 'year', 'label']].copy()
    rows = []
    for name, info in manifest['models'].items():
        model = joblib.load(LOT / f'{name}.joblib')
        if _digest(LOT / f'{name}.joblib') != info['sha256']:
            raise ValueError(f'Artefact modifié après le gel : {name}')
        score = positive_scores(model, test[features])
        predictions[name] = score
        rows.append(dict(model=name, role='décision gelée' if name == decision['model'] else 'descriptif',
                         **extended_metrics(test.label, score, info['threshold_2024'])))
    predictions.to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'all_models.csv', index=False)
    final = next(r for r in rows if r['model'] == decision['model'])
    write_json(out / 'result.json', dict(freeze_commit=freeze, **{k: v for k, v in final.items() if k != 'role'}))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', required=True, type=Path)
    evaluate(parser.parse_args().output)

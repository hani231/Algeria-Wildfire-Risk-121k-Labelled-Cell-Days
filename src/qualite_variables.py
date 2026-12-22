"""Valeurs manquantes et extrêmes des 24 variables, mesurées sur le train 2012–2023 seulement.

Une valeur est dite extrême si elle sort des moustaches de Tukey (quartiles ± 1,5 × écart interquartile).
Même règle que la section 4 du notebook 02 ; ni 2024 ni 2025 n'interviennent dans les bornes.

    python -m src.qualite_variables --output results/local_runs/qualite_variables
"""
import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing import development_inputs
from src.siad03_extensions.data import new_output


def quality_table(frame, features):
    data = frame[features]
    q1, q3 = data.quantile(.25), data.quantile(.75)
    spread = q3 - q1
    outside = (data.lt(q1 - 1.5 * spread) | data.gt(q3 + 1.5 * spread)).mean()
    table = pd.DataFrame({'manquants': data.isna().sum(), 'part_extremes': outside, 'asymetrie': data.skew(),
                          'min': data.min(), 'mediane': data.median(), 'max': data.max()})
    return table.rename_axis('variable').sort_values('part_extremes', ascending=False).reset_index()


def run(output):
    train, _, features, _, _ = development_inputs()
    folder = new_output(output)
    quality_table(train, features).to_csv(folder / 'variables_train.csv', index=False)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output))

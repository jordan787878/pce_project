"""Plot predicted and observed occultation counts against physical R_a."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_curve(path, value_column):
    data = pd.read_csv(path)
    radius = 'physical_R_a' if 'physical_R_a' in data else 'R_a'
    if radius not in data or value_column not in data:
        raise ValueError(f'{path} needs a physical R_a column and a {value_column} column')
    curve = data[[radius, value_column]].astype(float).sort_values(radius)
    if curve.empty or not np.isfinite(curve.to_numpy()).all():
        raise ValueError(f'{path} must contain finite radius and count values')
    return curve[radius], curve[value_column]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, nargs='+', action='extend', required=True,
                        help='One or more model prediction CSV files')
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Destination plot path')
    args = parser.parse_args()
    try:
        true_x, true_y = read_curve(args.truth, 'count')
        single = len(args.predictions) == 1
        stems = [path.stem for path in args.predictions]
        body, separator, _ = stems[0].partition('_')
        prefix = body + separator
        if not separator or not all(stem.startswith(prefix) for stem in stems):
            prefix = ''
        labels = [stem.removeprefix(prefix) for stem in stems]
        name = prefix + '_'.join(labels)
        output = args.output or Path('results/validation') / f'{name}_vs_truth.png'
        output.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        ax.plot(true_x, true_y, 'o-', color='black', label='Truth')
        markers = ['s', '^', 'D', 'v', 'P', 'X']
        for i, path in enumerate(args.predictions):
            pred_x, pred_y = read_curve(path, 'prediction')
            ax.plot(pred_x, pred_y, linestyle='--', marker=markers[i % len(markers)],
                    label=labels[i])
        title = name if single else 'Predicted and observed occultations'
        if prefix:
            asteroid = body[:1].upper() + body[1:]
            title = f'Predicted and observed occultations for {asteroid}'
        ax.set(xlabel=r'$R_a$', ylabel='Occultations (count)', title=title)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output, dpi=200)
        plt.close(fig)
        print(f'Saved {output}')
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

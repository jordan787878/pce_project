"""Plot predicted and observed occultation counts across physical parameter sweeps."""
import argparse
import fnmatch
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_sweep(prediction_paths, truth_path, labels, output, title, highlight=()):
    frames = [pd.read_csv(path) for path in prediction_paths]
    params = [key.removeprefix('physical_') for key in frames[0] if key.startswith('physical_')]
    tables = []
    for frame in frames:
        tables.append(frame.rename(columns=lambda c: c.removeprefix('physical_')))
    varying = [key for key in params if any(key in t and t[key].nunique() > 1 for t in tables)]
    x = 'R_a' if 'R_a' in varying or not varying else varying[0]
    groups = [key for key in varying if key != x]
    keys = groups + [x]
    truth = pd.read_csv(truth_path)
    aliases = {f'y{i}': key for i, key in enumerate(params, 1)}
    truth = truth.rename(columns=lambda c: aliases.get(c, c.removeprefix('physical_')))
    curves = []
    for frame, column, path in zip([truth] + tables, ['count'] + ['prediction'] * len(tables),
                                   [truth_path] + prediction_paths):
        missing = set(keys + [column]) - set(frame.columns)
        if missing:
            raise ValueError(f'{path} needs columns {sorted(missing)} to identify this sweep')
        data = frame[keys + [column]].astype(float)
        if data.empty or not np.isfinite(data.to_numpy()).all() or data.duplicated(keys).any():
            raise ValueError(f'{path} needs one finite observation per unique combination of {keys}')
        data = data.rename(columns={column: 'value'}).sort_values(keys)
        curves.append(data)
    if groups:
        grid = pd.MultiIndex.from_frame(curves[0][keys])
        for path, data in zip(prediction_paths, curves[1:]):
            if not grid.equals(pd.MultiIndex.from_frame(data[keys])):
                raise ValueError(f'{path} and {truth_path} have different parameter combinations')
    settings = curves[0][groups].drop_duplicates().itertuples(index=False, name=None) if groups else [()]
    markers = ['s', '^', 'D', 'v', 'P', 'X']
    # Highlight entries are shell-style patterns (e.g. 'ls_logN[0-9]*'), so the
    # same pattern keeps working when the training sample count N changes.
    unmatched = [pattern for pattern in highlight
                 if not any(fnmatch.fnmatchcase(label, pattern) for label in labels)]
    if unmatched:
        raise ValueError(f'--highlight patterns {unmatched} match none of the predictions {labels}')
    highlighted = {label for label in labels
                   if any(fnmatch.fnmatchcase(label, pattern) for pattern in highlight)}
    # Without --highlight every prediction is dashed; with it, highlighted
    # predictions are thick dashed lines and the others are thin dotted lines.
    styles = {label: dict(linestyle='--', lw=1.5) for label in labels}
    if highlight:
        styles = {label: dict(linestyle='--', lw=3.0) if label in highlighted
                  else dict(linestyle=':', lw=1.5) for label in labels}
    output.parent.mkdir(parents=True, exist_ok=True)
    for setting in settings:
        conditions = dict(zip(groups, setting))
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for i, (curve, label) in enumerate(zip(curves, ['Truth'] + labels)):
            for key, value in conditions.items():
                curve = curve[curve[key] == value]
            if i == 0:
                ax.plot(curve[x], curve.value, 'o-', color='black', label=label)
            else:
                ax.plot(curve[x], curve.value, marker=markers[(i-1) % len(markers)],
                        label=label, **styles[label])
        caption = ', '.join(f'{key}={value:g}' for key, value in conditions.items())
        ax.set(xlabel=r'$R_a$' if x == 'R_a' else x, ylabel='Occultations (count)',
               title=f'{title}\n{caption}' if caption else title)
        ax.grid(alpha=0.25)
        ax.legend()
        suffix = ''.join(f'_{key}_{value}' for key, value in conditions.items())
        destination = output.with_name(output.stem + suffix + output.suffix)
        fig.savefig(destination, dpi=200)
        plt.close(fig)
        print(f'Saved {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, nargs='+', action='extend', required=True,
                        help='One or more model prediction CSV files')
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Destination plot path')
    parser.add_argument('--highlight', nargs='+', default=[],
                        help="Label patterns to draw thick, e.g. 'ls_logN[0-9]*'; other predictions become dotted")
    args = parser.parse_args()
    try:
        single = len(args.predictions) == 1
        stems = [path.stem for path in args.predictions]
        body, separator, _ = stems[0].partition('_')
        prefix = body + separator
        if not separator or not all(stem.startswith(prefix) for stem in stems):
            prefix = ''
        labels = [stem.removeprefix(prefix) for stem in stems]
        name = prefix + '_'.join(labels)
        output = args.output or Path('results/validation') / f'{name}_vs_truth.png'
        title = name if single else 'Predicted and observed occultations'
        if prefix:
            asteroid = body[:1].upper() + body[1:]
            title = f'Predicted and observed occultations for {asteroid}'
        plot_sweep(args.predictions, args.truth, labels, output, title, highlight=args.highlight)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

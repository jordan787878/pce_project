"""Overlay held-out validation errors from several evaluate_models.py outputs.

Example:
    python plot_validation_comparison.py \
      --evaluations results/evaluation_ls results/evaluation_ls_log \
      --labels LS LS-log \
      --output results/comparison/ls_vs_ls_log_validation.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

COLUMNS = ['n', 'n_over_m', 'validation_first_row', 'validation_sample_count',
           'validation_relative_l2_error']


def load_curve(folder):
    path = Path(folder) / 'evaluation.csv'
    table = pd.read_csv(path)
    missing = sorted(set(COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f'{path} lacks {missing}; rerun evaluate_models.py on this folder')
    return path, table.sort_values('n')


def plot_comparison(folders, labels, output, title):
    if len(folders) != len(labels):
        raise ValueError('Give one label per evaluation folder')
    curves = [load_curve(folder) for folder in folders]
    # Errors are only comparable when every curve uses the same held-out rows.
    holdouts = {(int(t['validation_first_row'].iloc[0]), int(t['validation_sample_count'].iloc[0]))
                for _, t in curves}
    for path, table in curves:
        if table['validation_first_row'].nunique() != 1 or table['validation_sample_count'].nunique() != 1:
            raise ValueError(f'{path} mixes several held-out sets')
    if len(holdouts) != 1:
        raise ValueError(f'Held-out sets differ between {[str(p) for p, _ in curves]}: '
                         f'(first row, count) = {sorted(holdouts)}')
    first_row, count = holdouts.pop()
    markers = ['o', 's', '^', 'D', 'v']
    fig, axis = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    for i, ((_, table), label) in enumerate(zip(curves, labels)):
        axis.plot(table['n_over_m'], table['validation_relative_l2_error'],
                  marker=markers[i % len(markers)], lw=2, label=label)
    axis.set(xlabel='N / M', ylabel=r'Relative $L_2$ error $\|\hat u-u\|_2/\|u\|_2$', yscale='log',
             title=f'{title}\nheld-out rows {first_row}-{first_row + count - 1} ({count} samples)')
    axis.grid(alpha=0.25, which='both')
    axis.legend()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f'Saved {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evaluations', type=Path, nargs='+', required=True,
                        help='evaluate_models.py output folders containing evaluation.csv')
    parser.add_argument('--labels', nargs='+', required=True, help='Legend label per folder')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--title', default='Held-out validation error')
    args = parser.parse_args()
    try:
        plot_comparison(args.evaluations, args.labels, args.output, args.title)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

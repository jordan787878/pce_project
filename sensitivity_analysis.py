"""Plot global and slice-wise Sobol' sensitivities for saved Legendre PCEs."""
from __future__ import annotations
import argparse
import csv
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from utilities.sensitivity import sobol_indices, sliced_sobol_indices

BASE = Path(__file__).resolve().parent


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def analyze_model(model_path, output_dir, slice_dim=None, slice_points=101, top=6, log_y=True):
    """Analyze one model; slice_dim uses the user-facing one-based input number."""
    model_path, output_dir = Path(model_path), Path(output_dir)
    with np.load(model_path, allow_pickle=False) as model:
        if str(model['basis']) != 'orthonormal_legendre_uniform_minus1_1':
            raise ValueError(f'{model_path}: expected the orthonormal Legendre basis on [-1, 1]')
        c, idx = model['coefficients'], model['indices']
    global_result = sobol_indices(c, idx)
    d = idx.shape[1]
    if top < 1 or slice_points < 2:
        raise ValueError('top must be positive and slice_points must be at least 2')
    sliced = None
    if slice_dim is not None:
        if not 1 <= slice_dim <= d:
            raise ValueError(f'--slice-dim must be between 1 and {d}')
        sliced = sliced_sobol_indices(c, idx, slice_dim-1, np.linspace(-1, 1, slice_points))
    folder = model_path.stem
    parent = model_path.parent
    group = parent.parent if parent.name == 'models' else parent
    match = re.fullmatch(r'models_(deg[0-9]+)_(ls|cs)', group.name)
    if match and folder.startswith(f'pce_{match[2]}_'):
        folder = f'pce_{match[1]}_{folder.removeprefix("pce_")}'
    output_dir = output_dir / folder
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [f'y{i+1}' for i in range(d)]
    write_csv(output_dir / 'global_sobol.csv',
              ['input', 'first_order', 'total_order', 'pce_mean', 'pce_variance'],
              [(labels[i], global_result['first_order'][i], global_result['total_order'][i],
                global_result['mean'], global_result['variance']) for i in range(d)])
    fig, axis = plt.subplots(figsize=(max(9, d*0.45), 4.8), constrained_layout=True)
    x = np.arange(d)
    axis.bar(x-0.2, global_result['first_order'], width=0.4, label='First order')
    axis.bar(x+0.2, global_result['total_order'], width=0.4, label='Total order')
    axis.set(xticks=x, xticklabels=labels, ylabel="Sobol' index", ylim=(0, 1.05),
             title=f'{model_path.stem}: global sensitivity')
    axis.tick_params(axis='x', rotation=45)
    axis.grid(axis='y', alpha=0.25)
    axis.legend()
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    fig.text(0.5, 0.01, 'Total order includes all interactions; total indices need not sum to 1. '
             'Zero variance: indices undefined (NaN).', ha='center', fontsize=8)
    fig.savefig(output_dir / 'global_sobol.png', dpi=200)
    plt.close(fig)
    if sliced is not None:
        remaining = sliced['remaining_dimensions']
        write_csv(output_dir / f'sliced_y{slice_dim}.csv',
                  ['fixed_input', 'fixed_value', 'input', 'first_order', 'total_order',
                   'slice_mean', 'slice_variance'],
                  [(f'y{slice_dim}', value, labels[k], sliced['first_order'][i, j],
                    sliced['total_order'][i, j], sliced['mean'][i], sliced['variance'][i])
                   for i, value in enumerate(sliced['values']) for j, k in enumerate(remaining)])
        fig, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
        order = np.argsort(-np.nan_to_num(global_result['total_order'][remaining], nan=-1))[:top]
        highlighted = set(order.tolist())
        # Draw other inputs first so the dominant curves remain visible above them.
        for j in range(len(remaining)):
            if j not in highlighted:
                values = sliced['total_order'][:, j]
                if log_y:
                    values = np.where(values > 0, values, np.nan)
                axis.plot(sliced['values'], values, color='black', linewidth=1,
                          alpha=0.5, label='_nolegend_', antialiased=True, zorder=1)
        for color_index, j in enumerate(order):
            values = sliced['total_order'][:, j]
            if log_y:
                values = np.where(values > 0, values, np.nan)
            axis.plot(sliced['values'], values, color=f'C{color_index % 10}',
                      label=labels[remaining[j]], linewidth=2, antialiased=True,
                      solid_capstyle='round', solid_joinstyle='round', zorder=3)
        axis.set(xlabel=f'Fixed y{slice_dim} (standardized)', ylabel="Total Sobol' index",
                 title=f'{model_path.stem}: sensitivity along y{slice_dim} slices')
        if log_y:
            axis.set_yscale('log')
            positive = sliced['total_order'][np.isfinite(sliced['total_order'])
                                               & (sliced['total_order'] > 0)]
            lower = min(1e-3, float(positive.min())*0.8) if positive.size else 1e-3
            axis.set_ylim(max(np.finfo(float).tiny, lower), 1.05)
        else:
            axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.25)
        axis.legend(ncol=2, fontsize=9, title=f'Top {len(order)} inputs (global total index)')
        fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))
        fig.text(0.5, 0.01,
                 'Other inputs: black lines. The fixed input is excluded.\n'
                 'Zero-variance slices have undefined indices; zero indices are omitted on the log scale.',
                 ha='center', fontsize=8)
        fig.savefig(output_dir / f'sliced_y{slice_dim}.png', dpi=200)
        plt.close(fig)
    print(f'{model_path.name}: variance={global_result["variance"]:.8g}; saved to {output_dir}')
    return global_result, sliced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, nargs='+', help='One or more saved .npz model paths')
    parser.add_argument('--models-dir', type=Path, default=BASE / 'results/models')
    parser.add_argument('--output-dir', type=Path, default=BASE / 'results/sensitivity')
    parser.add_argument('--slice-dim', type=int, help='Fix this input number (1-based); omitted: global only')
    parser.add_argument('--slice-points', type=int, default=101,
                        help='Exact slice evaluations for smooth curves (default: 101)')
    parser.add_argument('--top', type=int, default=6,
                        help='Number of dominant inputs shown in color and legend; others black (default: 6)')
    args = parser.parse_args()
    paths = args.model if args.model else sorted(args.models_dir.glob('*.npz'))
    if not paths:
        parser.error(f'No .npz models found in {args.models_dir}')
    try:
        for path in paths:
            analyze_model(path, args.output_dir, args.slice_dim, args.slice_points, args.top)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

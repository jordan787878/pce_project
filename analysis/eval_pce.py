"""Evaluate saved first-N PCE models without fitting them again.

Same plots and metrics as the homework evaluate script, adapted to the
occultation data: models come from fit_pce.py (models_<tag>/pce_cs_first_N*.npz,
written when fit_pce.run is given convergence sizes), and the samples come from
design.csv and counts.csv instead of the homework data directory. Samples are
loaded with fit_pce.load_data, so their order (and therefore which rows are
"first N" and which are held out) is exactly the order used to fit the models.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utilities import design_matrix, pce_moments
from run_pce import load_data

BASE = Path(__file__).resolve().parent
BASIS = 'orthonormal_legendre_uniform_minus1_1'


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        model = {key: archive[key] for key in archive.files}
    if str(model['basis']) != BASIS or str(model['selection']) != 'first':
        raise ValueError(f'{path}: expected a first-N orthonormal Legendre model')
    c, idx = model['coefficients'], model['indices']
    if (c.ndim != 1 or idx.ndim != 2 or len(c) != len(idx)
            or not np.all(np.isfinite(c)) or not np.all(np.isfinite(idx))
            or np.any(idx < 0) or not np.all(idx == np.floor(idx))):
        raise ValueError(f'{path}: invalid coefficients or polynomial indices')
    if not np.all(idx[0] == 0) or np.any(np.all(idx[1:] == 0, axis=1)):
        raise ValueError(f'{path}: expected exactly one constant basis at index zero')
    if int(model['n']) < 1:
        raise ValueError(f'{path}: invalid training sample count')
    return model


def load_samples(draw_dir, occ_dir, models):
    """Inputs and outputs in fit order, in the units the models were fit in.

    Replaces the homework load_samples: reads design.csv and counts.csv via
    fit_pce.load_data, taking log10 of the counts if the models were fit to
    log10 counts. All models must share the same output and input names.
    """
    outputs = {str(model['output']) for _, model in models}
    names = {tuple(str(n) for n in model['names']) for _, model in models}
    if len(outputs) != 1 or len(names) != 1:
        raise ValueError('All models must share the same output and inputs')
    output = outputs.pop()
    log_output = output.startswith('log10 ')
    y, u, data_names, _ = load_data(draw_dir, occ_dir,
                                    output.removeprefix('log10 '), log_output)
    if tuple(data_names) != names.pop():
        raise ValueError('Input names in design.csv do not match the models')
    return y, u, output


def predict(y, coefficients, indices, batch_size=512):
    """Keep design-matrix memory bounded when evaluating many input rows."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    result = np.empty(len(y))
    for start in range(0, len(y), batch_size):
        stop = start + batch_size
        result[start:stop] = design_matrix(y[start:stop], indices) @ coefficients
    return result


def error_metrics(truth, predictions):
    residual = predictions - truth
    mse = float(np.mean(residual ** 2))
    norm = float(np.linalg.norm(truth))
    centered_norm_sq = float(np.sum((truth - np.mean(truth)) ** 2))
    return dict(
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(residual))),
        relative_l2=float(np.linalg.norm(residual) / norm) if norm else float('nan'),
        r2=1.0 - float(np.sum(residual ** 2)) / centered_norm_sq
        if centered_norm_sq else float('nan'),
    )


def evaluate(models_dir, draw_dir, occ_dir, output_dir, batch_size=512):
    paths = sorted(Path(models_dir).glob('pce_*_first_N*.npz'))
    if not paths:
        raise ValueError(f'No saved first-N models found in {models_dir}')
    models = [(path, load_model(path)) for path in paths]
    y, u, output = load_samples(draw_dir, occ_dir, models)
    # All models share the same holdout, disjoint from every first-N fit.
    holdout_start = max(int(model['n']) for _, model in models)
    if holdout_start >= len(u):
        raise ValueError('No common holdout remains after the largest training N')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_mean, ref_var = float(np.mean(u)), float(np.var(u))
    truth = u[holdout_start:]
    rows = []
    for path, model in models:
        c, indices = model['coefficients'], model['indices']
        predictions = predict(y[holdout_start:], c, indices, batch_size)
        mean, variance = pce_moments(c)
        row = dict(model=path.name, method=str(model['method']),
                   n=int(model['n']), m=len(c), n_over_m=int(model['n']) / len(c),
                   mean=mean, variance=variance,
                   reference_mean=ref_mean, reference_variance=ref_var,
                   mean_error=mean-ref_mean, variance_error=variance-ref_var,
                   holdout_start_index=holdout_start, holdout_count=len(truth),
                   **error_metrics(truth, predictions))
        rows.append(row)
        # Subsample only the visualization; metrics use every holdout row.
        shown = np.linspace(0, len(truth)-1, min(3000, len(truth)), dtype=int)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        axes[0].scatter(truth[shown], predictions[shown], s=8, alpha=0.3)
        lo = min(float(truth.min()), float(predictions.min()))
        hi = max(float(truth.max()), float(predictions.max()))
        axes[0].plot([lo, hi], [lo, hi], '--', color='gray')
        axes[0].set(xlabel=f'Observed {output}', ylabel='PCE prediction', title='Common holdout')
        axes[1].hist(predictions-truth, bins=60)
        axes[1].set(xlabel=f'Prediction minus observed {output}', ylabel='Count',
                    title='Holdout residuals')
        fig.suptitle(f'{path.stem}: RMSE={row["rmse"]:.4g}, R²={row["r2"]:.4g}')
        fig.savefig(output_dir / f'{path.stem}_predictions.png', dpi=200)
        plt.close(fig)
        print(f'{path.name}: mean={mean:.8g}, variance={variance:.8g}, '
              f'holdout RMSE={row["rmse"]:.6g}, R²={row["r2"]:.6g}')

    rows.sort(key=lambda row: (row['method'], row['n']))
    with (output_dir / 'evaluation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in sorted({row['method'] for row in rows}):
        selected = [row for row in rows if row['method'] == method]
        x = [row['n_over_m'] for row in selected]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        for axis, field, ref in zip(axes, ('mean', 'variance'), (ref_mean, ref_var)):
            axis.plot(x, [row[field] for row in selected], 'o-', lw=2, label='First N rows')
            axis.axhline(ref, color='gray', linestyle='--',
                         label=f'{len(u):,}-sample reference')
            axis.set(xlabel='N / M', ylabel=f'PCE {field} of {output}')
            axis.grid(alpha=0.25)
            axis.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
            axis.legend(fontsize=8)
        fig.suptitle(f'Saved {method.upper()} models: mean and variance')
        fig.savefig(output_dir / f'{method}_convergence.png', dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for method in sorted({row['method'] for row in rows}):
        selected = [row for row in rows if row['method'] == method]
        for axis, field in zip(axes, ('relative_l2', 'r2')):
            axis.plot([row['n_over_m'] for row in selected],
                      [row[field] for row in selected], 'o-', label=method.upper())
    for axis, label in zip(axes, ('Relative L2 error', 'R²')):
        axis.set(xlabel='N / M', ylabel=label)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1].axhline(1.0, color='tab:green', linestyle='--', linewidth=1.3,
                   label='R² = 1: perfect predictions')
    axes[1].legend(loc='upper left', fontsize=8)
    axes[1].text(
        0.97, 0.06,
        'R²: coefficient of determination\n'
        '1 = perfect predictions\n'
        '0 = same squared error as predicting the holdout mean\n'
        '< 0 = worse than that baseline\n'
        'Approaching 1 as N grows indicates\n'
        'improving holdout predictions.',
        transform=axes[1].transAxes, ha='right', va='bottom', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                  edgecolor='0.75', alpha=0.95),
    )
    fig.suptitle(f'Common holdout: {len(truth):,} rows after the first {holdout_start:,}')
    fig.savefig(output_dir / 'holdout_errors.png', dpi=200)
    plt.close(fig)
    print(f'Saved evaluation to {output_dir}')
    return rows


if __name__ == '__main__':
    project = Path('/Users/zael5647/pce_project/data/project')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=project / 'pce/models_p2_log_aug')
    parser.add_argument('--draw-dir', type=Path, default=project / 'meshes/generated')
    parser.add_argument('--occ-dir', type=Path, default=project / 'occultations')
    parser.add_argument('--output-dir', type=Path, default=project / 'pce/evaluation_p2_log_aug')
    parser.add_argument('--batch-size', type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    try:
        evaluate(args.models_dir, args.draw_dir, args.occ_dir, args.output_dir, args.batch_size)
    except ValueError as error:
        parser.exit(1, f'{error}\n')
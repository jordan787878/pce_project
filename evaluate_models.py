"""Compare saved PCE means and variances with full-data empirical moments.

Also reports the prediction error on a fixed held-out set: every row after the
largest training sample count among the evaluated models. For example, if the
largest model uses the first 684 rows, rows 685 onward are used for validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utilities import design_matrix, load_samples, pce_moments

BASE = Path(__file__).resolve().parent
BASIS = 'orthonormal_legendre_uniform_minus1_1'


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        model = {key: archive[key] for key in archive.files}
    if str(model['basis']) != BASIS or str(model['selection']) != 'first':
        raise ValueError(f'{path}: expected a first-N orthonormal Legendre model')
    c, idx = model['coefficients'], model['indices']
    if (c.ndim != 1 or not len(c) or idx.ndim != 2 or len(c) != len(idx)
            or not np.all(np.isfinite(c)) or not np.all(np.isfinite(idx))
            or np.any(idx < 0) or not np.all(idx == np.floor(idx))):
        raise ValueError(f'{path}: invalid coefficients or polynomial indices')
    if not np.all(idx[0] == 0) or np.any(np.all(idx[1:] == 0, axis=1)):
        raise ValueError(f'{path}: expected exactly one constant basis at index zero')
    if int(model['n']) < 1:
        raise ValueError(f'{path}: invalid training sample count')
    return model



def dataset_fingerprint(y, u):
    """Fingerprint ordered input/output values, independent of file paths."""
    digest = hashlib.sha256()
    for values in (y, u):
        array = np.asarray(values, dtype='<f8', order='C')
        digest.update(str(array.shape).encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def reference_data_dir(config_path):
    """Resolve the common reference dataset without reading other model folders."""
    config_path = Path(config_path).resolve()
    with config_path.open() as stream:
        config = json.load(stream)
    if (not isinstance(config, dict) or set(config) != {'data_dir'}
            or not isinstance(config['data_dir'], str) or not config['data_dir']):
        raise ValueError('Evaluation config must contain only a data_dir path')
    return (config_path.parent / config['data_dir']).resolve()


def population_reference(y, u):
    return dict(dataset_sha256=dataset_fingerprint(y, u), reference_sample_count=len(u),
                reference_mean=float(np.mean(u)), reference_variance=float(np.var(u, ddof=0)),
                variance_ddof=0, reference_type='empirical Monte Carlo')


def moment_errors(mean, variance, reference):
    ref_mean, ref_var = reference['reference_mean'], reference['reference_variance']
    return dict(mean=mean, variance=variance,
                reference_mean=ref_mean, reference_variance=ref_var,
                reference_sample_count=reference['reference_sample_count'],
                dataset_sha256=reference['dataset_sha256'],
                mean_error=mean-ref_mean, variance_error=variance-ref_var,
                mean_relative_error=abs(mean-ref_mean)/abs(ref_mean) if ref_mean else float('nan'),
                variance_relative_error=abs(variance-ref_var)/abs(ref_var) if ref_var else float('nan'))


def predict_counts(model, y, path):
    """Evaluate a saved PCE on count scale, undoing any output transform."""
    transform = str(model.get('output_transform', 'identity'))
    if transform not in ('identity', 'log10'):
        raise ValueError(f'{path}: unsupported output transform {transform!r}')
    counts = np.empty(len(y))
    try:
        with np.errstate(over='raise', invalid='raise'):
            for start in range(0, len(y), 512):
                batch = slice(start, start + 512)
                values = design_matrix(y[batch], model['indices']) @ model['coefficients']
                counts[batch] = np.power(10.0, values) if transform == 'log10' else values
    except FloatingPointError as error:
        raise ValueError(f'{path}: count-scale predictions exceed numerical range') from error
    return counts


def validation_errors(prediction, truth):
    """Relative L2 error and RMSE of count-scale predictions on held-out rows."""
    residual = prediction - truth
    return dict(validation_relative_l2_error=float(np.linalg.norm(residual) / np.linalg.norm(truth)),
                validation_rmse=float(np.sqrt(np.mean(residual ** 2))))


def write_validation(output_dir, rows, first_row, last_row):
    """Plot held-out relative L2 error against N/M, one figure per method."""
    output_dir = Path(output_dir)
    for method in sorted({row['method'] for row in rows}):
        selected = sorted((row for row in rows if row['method'] == method), key=lambda row: row['n'])
        fig, axis = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
        axis.plot([row['n_over_m'] for row in selected],
                  [row['validation_relative_l2_error'] for row in selected], 'o-', lw=2,
                  label='First N rows')
        axis.set(xlabel='N / M', ylabel=r'Relative $L_2$ error $\|\hat u-u\|_2/\|u\|_2$',
                 yscale='log',
                 title=f'Saved {method.upper()} models: held-out validation error\n'
                       f'rows {first_row}-{last_row} ({last_row - first_row + 1} samples)')
        axis.grid(alpha=0.25, which='both')
        axis.legend(fontsize=8)
        fig.savefig(output_dir / f'{method}_validation.png', dpi=200)
        plt.close(fig)
    print(f'Saved held-out validation (rows {first_row}-{last_row}) to {output_dir}')


def write_evaluation(output_dir, rows, reference):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'reference.json').open('w') as stream:
        json.dump(reference, stream, indent=2)
        stream.write('\n')
    rows.sort(key=lambda row: (row['method'], row['n']))
    with (output_dir / 'evaluation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in sorted({row['method'] for row in rows}):
        selected = [row for row in rows if row['method'] == method]
        is_gp = method == 'gp'
        x_field = 'n' if is_gp else 'n_over_m'
        x = [row[x_field] for row in selected]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        for axis, field, ref in zip(axes, ('mean', 'variance'), (reference['reference_mean'], reference['reference_variance'])):
            axis.plot(x, [row[field] for row in selected], 'o-', lw=2, label='First N rows')
            axis.axhline(ref, color='gray', linestyle='--',
                         label=f'{reference["reference_sample_count"]:,}-sample MC reference')
            axis.set(xlabel='Training samples (N)' if is_gp else 'N / M',
                     ylabel=f'{"GP" if is_gp else "PCE"} {field}')
            axis.grid(alpha=0.25)
            axis.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
            axis.legend(fontsize=8)
        fig.suptitle(f'Saved {method.upper()} models: mean and variance')
        fig.savefig(output_dir / f'{method}_convergence.png', dpi=200)
        plt.close(fig)
    print(f'Saved moment evaluation to {output_dir}')


def evaluate(models_dir, data_dir, output_dir, evaluation_config=None):
    """Compare count-scale model moments with the full empirical reference."""
    paths = sorted(Path(models_dir).glob('pce_*_first_N*.npz'))
    if not paths:
        raise ValueError(f'No saved first-N models found in {models_dir}')
    models = [(path, load_model(path)) for path in paths]
    if evaluation_config is not None:
        shared_data_dir = reference_data_dir(evaluation_config)
        if data_dir is not None and Path(data_dir).resolve() != shared_data_dir:
            raise ValueError('--data-dir differs from the reference dataset in the evaluation config')
        data_dir = shared_data_dir
    if data_dir is None:
        raise ValueError('Specify data_dir or an evaluation_config with the reference dataset')
    y, u = load_samples(data_dir)
    if any(model['indices'].shape[1] != y.shape[1] for _, model in models):
        raise ValueError('Model input dimension does not match the reference dataset')
    reference = population_reference(y, u)
    # Fixed held-out set: rows after the largest training prefix in this folder.
    holdout_start = max(int(model['n']) for _, model in models)
    if holdout_start >= len(u):
        raise ValueError(f'No held-out rows: the largest model uses {holdout_start} of {len(u)} samples')
    y_valid, u_valid = y[holdout_start:], np.ravel(u[holdout_start:])
    print(f'Held-out validation set: rows {holdout_start + 1}-{len(u)} ({len(u_valid)} samples)')
    print(f'{len(u):,}-sample empirical reference: mean={reference["reference_mean"]:.8g}, '
          f'variance={reference["reference_variance"]:.8g}; dataset SHA256={reference["dataset_sha256"][:12]}')
    rows = []
    for path, model in models:
        transform = str(model.get('output_transform', 'identity'))
        if transform == 'identity':
            mean, variance = pce_moments(model['coefficients'])
        else:
            counts = predict_counts(model, y, path)
            with np.errstate(over='raise', invalid='raise'):
                try:
                    mean, variance = float(counts.mean()), float(counts.var(ddof=0))
                except FloatingPointError as error:
                    raise ValueError(f'{path}: count-scale moments exceed numerical range') from error
        validation = validation_errors(predict_counts(model, y_valid, path), u_valid)
        m = len(model['coefficients'])
        rows.append(dict(model=path.name, method=str(model['method']), output_transform=transform,
                         n=int(model['n']), m=m, n_over_m=int(model['n'])/m,
                         **moment_errors(mean, variance, reference),
                         validation_first_row=holdout_start + 1,
                         validation_sample_count=len(u_valid), **validation))
        print(f'{path.name}: mean={mean:.8g}, variance={variance:.8g}, '
              f'held-out relative L2 error={validation["validation_relative_l2_error"]:.4g}')
    write_evaluation(output_dir, rows, reference)
    write_validation(output_dir, rows, holdout_start + 1, len(u))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=BASE / 'results/models')
    parser.add_argument('--data-dir', type=Path,
                        help='Must match the reference data_dir in the evaluation config')
    parser.add_argument('--evaluation-config', type=Path,
                        default=BASE / 'configs/pce_evaluation.json',
                        help='Shared reference dataset for mean and variance comparisons')
    parser.add_argument('--output-dir', type=Path, default=BASE / 'results/evaluation')
    args = parser.parse_args()
    try:
        evaluate(args.models_dir, args.data_dir, args.output_dir,
                 evaluation_config=args.evaluation_config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')

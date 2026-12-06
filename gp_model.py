"""Fit a Gaussian process to paired draws or predict event counts from JSON."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from evaluate_models import moment_errors, population_reference, reference_data_dir, write_evaluation
from main import load_sample_sizes
from predict_models import DEFAULT_DESIGN, default_prediction_path, expand_parameters, standardize_inputs
from utilities import load_input_names, load_samples


DEFAULT_MODELS_DIR = Path('results/models_gp/models')


def report_error(label, observed, predicted):
    error = predicted - observed
    rmse = np.sqrt(np.mean(error**2))
    scale = np.linalg.norm(observed)
    relative = f'{np.linalg.norm(error) / scale:.3%}' if scale else 'undefined (zero output norm)'
    print(f'{label} (N={len(observed)}): RMSE={rmse:.3f} counts, relative L2 error={relative}')


def predict_counts(archive, x, uncertainty=False):
    """Use the inverse-transformed point estimate for parity with log-count PCE."""
    model = archive['model']
    transform = archive.get('output_transform', 'identity')
    if transform == 'identity':
        if uncertainty:
            mean, std = model.predict(x, return_std=True)
            return mean, mean, std
        return model.predict(x)
    if transform != 'log10':
        raise ValueError(f'Unknown output transform: {transform}')
    with np.errstate(over='raise', invalid='raise'):
        if not uncertainty:
            return np.power(10., model.predict(x))
        mu, sigma = model.predict(x, return_std=True)
        point = np.power(10., mu)
        log_variance = (np.log(10.) * sigma)**2
        mean = np.exp(np.log(10.) * mu + log_variance / 2)
        std = mean * np.sqrt(np.expm1(log_variance))
        return point, mean, std


def fit(data_dir, n_train, output_dir, ls_config=None, log_count=False):
    x, counts = load_samples(data_dir)
    names = load_input_names(data_dir, x.shape[1])
    n = len(counts) if n_train is None else n_train
    sizes = load_sample_sizes(ls_config, len(counts), 'GP') if ls_config is not None else [n]
    if min(sizes) < 2 or max(sizes) > len(counts):
        raise ValueError(f'GP training sizes must be between 2 and {len(counts)}')
    if log_count and np.any(counts[:max(sizes)] <= 0):
        raise ValueError('--log_count requires strictly positive training counts')
    if output_dir is None:
        output_dir = Path('results/models_gp_log/models') if log_count else DEFAULT_MODELS_DIR
    for n in sizes:
        fit_first_n(x, counts, names, n, output_dir, log_count)


def fit_first_n(x, counts, names, n, output_dir, log_count=False):
    # Learn a separate length scale for each standardized physical parameter.
    kernel = (ConstantKernel() * Matern(length_scale=np.ones(x.shape[1]), nu=2.5)
              + WhiteKernel(noise_level=0.001, noise_level_bounds=(1e-8, 1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
    print(f'Fitting GP on the first {n} paired draws with {len(names)} inputs.', flush=True)
    gp.fit(x[:n], np.log10(counts[:n]) if log_count else counts[:n])
    archive = {'model': gp, 'names': names, 'output_transform': 'log10' if log_count else 'identity'}
    report_error('Training', counts[:n], predict_counts(archive, x[:n]))
    if n < len(counts):
        report_error('Held-out', counts[n:], predict_counts(archive, x[n:]))

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'gpN{n}.joblib'
    joblib.dump(archive, path, compress=3)
    print(f'Saved {path}')


def predict(model_path, input_path, design_file, input_space, allow_extrapolation, output):
    archive = joblib.load(model_path)
    names = archive['names']
    with input_path.open() as stream:
        values = expand_parameters(json.load(stream), names, input_space)
    x = standardize_inputs(values, names, design_file, input_space, allow_extrapolation)
    point, _, std = predict_counts(archive, x, uncertainty=True)

    path = output or default_prediction_path(input_path, model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', *[f'{input_space}_{name}' for name in names],
                         'prediction', 'predictive_std'])
        for case, (inputs, estimate, uncertainty) in enumerate(zip(values, point, std), start=1):
            writer.writerow([case, *inputs, estimate, uncertainty])
            print(f'Case {case}: {estimate:.3f} counts (predictive SD {uncertainty:.3f})')
    print(f'Saved {path}')


def compare_moments(model_path, data_dir, output):
    """Compare observed and modeled moments under equal weights on the paired draws."""
    x, counts = load_samples(data_dir)
    archive = joblib.load(model_path)
    if list(archive['names']) != load_input_names(data_dir, x.shape[1]):
        raise ValueError('Reference input names or column order differ from the saved GP')

    predictions, conditional_mean, std = predict_counts(archive, x, uncertainty=True)
    mean = float(np.mean(predictions))
    variance = float(np.var(predictions, ddof=0))
    total_variance = float(np.var(conditional_mean, ddof=0) + np.mean(std**2))
    comparisons = [
        ('mean_counts', mean, float(np.mean(counts))),
        ('variance_counts_squared', variance, float(np.var(counts, ddof=0))),
        ('total_predictive_variance_counts_squared', total_variance, float(np.var(counts, ddof=0))),
    ]
    print(f'Comparing {model_path.name} with observations on all {len(counts)} paired draws.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'reference_sample_count', 'quantity', 'gp', 'reference',
                         'signed_error', 'absolute_relative_error_pct'])
        for label, estimate, reference in comparisons:
            error = estimate - reference
            pct = 100 * abs(error / reference) if reference else None
            writer.writerow([model_path.name, len(counts), label, estimate, reference, error, pct])
            relative = f'{pct:.3f}%' if pct is not None else 'undefined'
            print(f'{label}: GP={estimate:,.6g}, reference={reference:,.6g}, '
                  f'absolute relative error={relative}')
    print(f'Saved {output}')


def evaluate_sweep(models_dir, ls_config, evaluation_config, output_dir):
    data_dir = reference_data_dir(evaluation_config)
    x, counts = load_samples(data_dir)
    names = load_input_names(data_dir, x.shape[1])
    reference = population_reference(x, counts)
    rows = []
    for n in load_sample_sizes(ls_config, len(counts), 'GP'):
        path = models_dir / f'gpN{n}.joblib'
        archive = joblib.load(path)
        model = archive['model']
        if list(archive['names']) != names or not np.array_equal(model.X_train_, x[:n]):
            raise ValueError(f'{path} does not match the first {n} reference inputs')
        predictions = predict_counts(archive, x)
        mean = float(np.mean(predictions))
        variance = float(np.var(predictions, ddof=0))
        rows.append(dict(model=path.name, method='gp', n=n,
                         **moment_errors(mean, variance, reference)))
        print(f'{path.name}: mean={mean:.8g}, variance={variance:.8g}')
    write_evaluation(output_dir, rows, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('fit', help='Fit a GP to event counts')
    train.add_argument('--data-dir', type=Path, default=Path('data/new'))
    sampling = train.add_mutually_exclusive_group()
    sampling.add_argument('--ls-config', type=Path, help='Fit the first N draws for each configured sample size')
    sampling.add_argument('--n-train', type=int, help='First N paired draws (default: all)')
    train.add_argument('--log_count', action='store_true', help='Fit log10(count) for positive counts')
    train.add_argument('--output-dir', type=Path, help='Destination for saved models')
    infer = commands.add_parser('predict', help='Predict using a saved GP')
    infer.add_argument('--model', type=Path, required=True, help='Trusted GP joblib archive')
    infer.add_argument('--input', type=Path, required=True, help='Parameter JSON')
    infer.add_argument('--input-space', choices=['physical', 'standardized'], default='physical')
    infer.add_argument('--design-file', type=Path, default=DEFAULT_DESIGN)
    infer.add_argument('--allow-extrapolation', action='store_true')
    infer.add_argument('--output', type=Path, help='Destination CSV')
    moments = commands.add_parser('moments', help='Compare population moments on all paired draws')
    moments.add_argument('--model', type=Path, required=True, help='Trusted GP joblib archive')
    moments.add_argument('--data-dir', type=Path, default=Path('data/new'))
    moments.add_argument('--output', type=Path, help='Moment comparison CSV destination')
    evaluate = commands.add_parser('evaluate', help='Plot GP moments for the LS sample-size sweep')
    evaluate.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    evaluate.add_argument('--ls-config', type=Path, default=Path('configs/pce_ls_fitted_sample_size.json'))
    evaluate.add_argument('--evaluation-config', type=Path, default=Path('configs/pce_evaluation.json'))
    evaluate.add_argument('--output-dir', type=Path, default=Path('results/evaluation_gp'))
    args = parser.parse_args()
    try:
        if args.command == 'fit':
            fit(args.data_dir, args.n_train, args.output_dir, args.ls_config, args.log_count)
        elif args.command == 'evaluate':
            evaluate_sweep(args.models_dir, args.ls_config, args.evaluation_config, args.output_dir)
        elif args.command == 'moments':
            output = args.output or Path('results/gp/evaluation') / f'{args.model.stem}_moments.csv'
            compare_moments(args.model, args.data_dir, output)
        else:
            predict(args.model, args.input, args.design_file, args.input_space,
                    args.allow_extrapolation, args.output)
    except (OSError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

"""Predict saved Legendre PCE outputs from physical or standardized JSON inputs."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np

from utilities import design_matrix
from utilities.sensitivity import validate_pce

BASE = Path(__file__).resolve().parent
DEFAULT_DESIGN = BASE / 'data/project/meshes/generated/design.json'
DEFAULT_TRAINING_INPUTS = BASE / 'data/new/y_samples.csv'
BASIS = 'orthonormal_legendre_uniform_minus1_1'


def load_prediction_model(model_path, training_inputs=DEFAULT_TRAINING_INPUTS,
                          input_space='physical'):
    with np.load(model_path, allow_pickle=False) as archive:
        if str(archive['basis']) != BASIS:
            raise ValueError('Expected an orthonormal Legendre model on [-1, 1]')
        coefficients, indices = validate_pce(archive['coefficients'], archive['indices'])
        dimension = indices.shape[1]
        if dimension < 1:
            raise ValueError('The model must have at least one input')
        if 'names' in archive:
            raw_names = archive['names']
            if raw_names.shape != (dimension,):
                raise ValueError('Saved input names do not match the model dimension')
            names = [str(name) for name in raw_names]
        else:
            names = None
            if training_inputs is not None and Path(training_inputs).is_file():
                with Path(training_inputs).open(newline='') as stream:
                    columns = next(csv.reader(stream))
                candidate = [name[3:] for name in columns if name.startswith('xi_')]
                if len(candidate) == dimension:
                    names = candidate
            if names is None:
                if input_space == 'physical':
                    raise ValueError('Model has no input names. Supply --training-inputs with '
                                     'the original xi_* CSV columns, or use standardized inputs.')
                names = [f'y{i+1}' for i in range(dimension)]
        if len(set(names)) != dimension or any(not name for name in names):
            raise ValueError('Input names must be nonempty and unique')
        if 'output_transform' in archive:
            transform = str(archive['output_transform'])
        else:
            # Legacy analysis/run_pce.py archives label their modeled output explicitly.
            transform = 'log10' if str(archive.get('output', '')).startswith('log10 ') else 'identity'
        if transform not in ('identity', 'log10'):
            raise ValueError(f'Unsupported saved output transform: {transform}')
    return coefficients, indices, names, transform


def expand_parameters(document, names, input_space='physical'):
    """Expand scalar/list values into Cartesian sweeps, in model column order."""
    records = document if isinstance(document, list) else [document]
    if not records:
        raise ValueError('Input JSON must contain at least one parameter set')
    cases = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Input JSON must be a parameter object or a list of parameter objects')
        choices, used = [], set()
        for j, name in enumerate(names):
            aliases = {name, f'y{j+1}'}
            if input_space == 'standardized':
                aliases.add(f'xi_{name}')
            found = aliases.intersection(record)
            if len(found) != 1:
                raise ValueError(f'Provide exactly one value for {name} (alias y{j+1})')
            key = next(iter(found))
            if key in used:
                raise ValueError(f'Ambiguous input alias: {key}')
            used.add(key)
            values = record[key] if isinstance(record[key], list) else [record[key]]
            if not values or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                 or not np.isfinite(value) for value in values):
                raise ValueError(f'{key} must contain finite numeric values')
            choices.append(values)
        extra = set(record)-used
        if extra:
            raise ValueError(f'Unknown input parameters: {sorted(extra)}')
        cases.extend(itertools.product(*choices))
    return np.asarray(cases, dtype=float)


def standardize_inputs(values, names, design_file=DEFAULT_DESIGN,
                       input_space='physical', allow_extrapolation=False):
    if input_space == 'standardized':
        standardized = values.copy()
    elif input_space == 'physical':
        with Path(design_file).open() as stream:
            document = json.load(stream)
        bounds = document.get('bounds', document)
        try:
            limits = np.asarray([bounds[name] for name in names], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Design file must provide training bounds for every named input') from error
        if (limits.shape != (len(names), 2) or not np.all(np.isfinite(limits))
                or np.any(limits[:, 1] <= limits[:, 0])):
            raise ValueError('Each input bound must be a finite [lower, upper] pair with lower < upper')
        standardized = 2*(values-limits[:, 0])/(limits[:, 1]-limits[:, 0])-1
    else:
        raise ValueError('input_space must be physical or standardized')
    outside = np.any(np.abs(standardized) > 1+1e-12, axis=0)
    if np.any(outside) and not allow_extrapolation:
        invalid = [name for name, flag in zip(names, outside) if flag]
        raise ValueError(f'Inputs outside the training bounds: {invalid}. '
                         'Use --allow-extrapolation only if intentional.')
    return standardized


def predict_from_json(input_path, model_path, input_space='physical',
                      design_file=DEFAULT_DESIGN, training_inputs=DEFAULT_TRAINING_INPUTS,
                      allow_extrapolation=False):
    coefficients, indices, names, transform = load_prediction_model(
        model_path, training_inputs, input_space)
    with Path(input_path).open() as stream:
        values = expand_parameters(json.load(stream), names, input_space)
    standardized = standardize_inputs(values, names, design_file, input_space, allow_extrapolation)
    modeled = np.empty(len(values))
    for start in range(0, len(values), 512):
        stop = start+512
        modeled[start:stop] = design_matrix(standardized[start:stop], indices) @ coefficients
    with np.errstate(over='raise', invalid='raise'):
        predictions = np.power(10., modeled) if transform == 'log10' else modeled.copy()
    if not np.all(np.isfinite(predictions)):
        raise ValueError('The model produced non-finite predictions')
    return dict(names=names, input_values=values, standardized_inputs=standardized,
                modeled_values=modeled, predictions=predictions, output_transform=transform)


def save_predictions(path, result, input_space):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = result['names']
    input_columns = [f'{input_space}_{name}' for name in names]
    xi_columns = [f'xi_{name}' for name in names]
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case']+input_columns+xi_columns+['pce_value', 'prediction', 'output_transform'])
        for i, prediction in enumerate(result['predictions']):
            writer.writerow([i+1]+result['input_values'][i].tolist()
                            +result['standardized_inputs'][i].tolist()
                            +[result['modeled_values'][i], prediction, result['output_transform']])


def default_prediction_path(input_path, model_path):
    """Compact labels: arrokoth_params_fit + pce_ls_first_N684 -> arrokoth_lsN684."""
    body = Path(input_path).stem.removesuffix('_params_fit')
    model_stem = Path(model_path).stem
    match = re.fullmatch(r'pce_(ls|cs)_first_N(\d+)', model_stem)
    model_label = f'{match.group(1)}N{match.group(2)}' if match else model_stem.removeprefix('pce_')
    if match:
        parent = Path(model_path).parent
        group = parent.parent if parent.name == 'models' else parent
        degree = re.fullmatch(rf'models_(deg[0-9]+)_{match[1]}', group.name)
        if degree:
            model_label = f'{degree[1]}_{model_label}'
    return BASE / 'results/predictions' / f'{body}_{model_label}.csv'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', '--y-file', dest='input_path', type=Path, required=True,
                        help='JSON parameter file; scalars or lists for parameter sweeps')
    parser.add_argument('--model', type=Path, required=True, help='Saved LS or CS .npz model')
    parser.add_argument('--input-space', choices=['physical', 'standardized'], default='physical')
    parser.add_argument('--design-file', type=Path, default=DEFAULT_DESIGN,
                        help='Training bounds JSON for mapping physical inputs to [-1, 1]')
    parser.add_argument('--training-inputs', type=Path, default=DEFAULT_TRAINING_INPUTS,
                        help='Original training input CSV; provides xi_* order for models without names')
    parser.add_argument('--allow-extrapolation', action='store_true')
    parser.add_argument('--output', type=Path, help='Prediction CSV destination')
    args = parser.parse_args()
    try:
        result = predict_from_json(args.input_path, args.model, args.input_space,
                                   args.design_file, args.training_inputs, args.allow_extrapolation)
        output = args.output or default_prediction_path(args.input_path, args.model)
        save_predictions(output, result, args.input_space)
        varying = np.flatnonzero(np.ptp(result['input_values'], axis=0) > 0)
        print('case,'+','.join([result['names'][j] for j in varying]+['prediction']))
        for i, prediction in enumerate(result['predictions']):
            fields = [str(i+1)]+[f'{result["input_values"][i, j]:.8g}' for j in varying]
            print(','.join(fields+[f'{prediction:.10g}']))
        print(f'Saved {len(result["predictions"])} predictions to {output}')
    except (OSError, ValueError, KeyError, StopIteration, FloatingPointError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

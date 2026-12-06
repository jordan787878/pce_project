"""Compare first-N LS and CS PCE coefficient magnitudes by polynomial term."""
import argparse
from pathlib import Path

import numpy as np
from evaluate_models import load_model
import matplotlib.pyplot as plt


def plot(reference_path, cs_paths, output):
    ref = load_model(reference_path)
    if str(ref['method']) != 'ls':
        raise ValueError(f'{reference_path}: expected an LS reference')
    if isinstance(cs_paths, (str, Path)):
        cs_paths = [cs_paths]
    transform = str(ref.get('output_transform', 'identity'))
    terms = list(map(tuple, ref['indices']))
    series = [(ref['coefficients'], f"LS reference (N={int(ref['n'])})",
               dict(marker='s', facecolors='none', edgecolors='black', s=27))]
    markers = ['o', '^', 'D', 'v', 'P', 'X']
    colors = ['firebrick', 'tab:blue', 'tab:green', 'tab:purple', 'tab:orange', 'tab:cyan']
    for i, path in enumerate(map(Path, cs_paths)):
        cs = load_model(path)
        if str(cs['method']) != 'cs':
            raise ValueError(f'{path}: expected a CS model')
        if transform != str(cs.get('output_transform', 'identity')):
            raise ValueError(f'{path}: output transform differs from the reference')
        if 'names' in ref and 'names' in cs and not np.array_equal(ref['names'], cs['names']):
            raise ValueError(f'{path}: input names or order differ from the reference')
        cs_by_term = dict(zip(map(tuple, cs['indices']), cs['coefficients']))
        if (len(set(terms)) != len(terms) or len(cs_by_term) != len(cs['indices'])
                or set(terms) != cs_by_term.keys()):
            raise ValueError(f'{path}: expected the same unique polynomial terms as the reference')

        group = path.parent.parent if path.parent.name == 'models' else path.parent
        label = group.name.removeprefix('models_') if len(cs_paths) > 1 else 'Compressive sensing'
        series.append(([cs_by_term[t] for t in terms], f"{label or path.stem} (N={int(cs['n'])})",
                       dict(marker=markers[i % len(markers)], color=colors[i % len(colors)], s=13)))

    index = np.arange(1, len(terms) + 1)
    for i, cs_series in enumerate(series[1:], start=1):
        destination = output
        if len(cs_paths) > 1:
            destination = output.with_name(f'{output.stem}_cs{i}{output.suffix}')
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        for values, label, style in (series[0], cs_series):
            magnitude = np.abs(values)
            positive = magnitude > 0
            ax.scatter(index[positive], magnitude[positive], **style,
                       label=f'{label}, {positive.sum()}/{len(terms)} nonzero')
        ax.set(xscale='log', yscale='log', xlabel='Polynomial basis index (LS ordering)',
               ylabel=r'Coefficient magnitude $|c_j|$',
               title='PCE coefficients for log₁₀(count)' if transform == 'log10' else 'PCE coefficients')
        ax.grid(which='major', alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend()
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200)
        plt.close(fig)
        print(f'Saved {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--cs', type=Path, nargs='+', action='extend', required=True)
    parser.add_argument('--output', type=Path,
                        help='Plot filename. Multiple CS inputs add _cs1, _cs2, etc. in input order.')
    args = parser.parse_args()
    comparison = args.cs[0].stem if len(args.cs) == 1 else f'{len(args.cs)}_cs_models'
    output = args.output or Path('results/comparison') / f'{args.reference.stem}_vs_{comparison}_coefficients.png'
    try:
        plot(args.reference, args.cs, output)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f'{error}\n')

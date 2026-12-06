"""ASEN 6412 HW5 P1, following Lecture 7 non-intrusive LS slides 63-66.

Part 1 fits the sampled outputs by minimizing ||Psi c - u||_2.
Part 2 compares BPDN against minimum-norm LS at identical first-N inputs.

Examples:
    python main.py --method ls
    python main.py --method cs
    python main.py --method both --random-reps 10

Runs from the project root. All results are saved under results/.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utilities import (
    load_samples, total_degree_indices, design_matrix,
    least_squares_fit, pce_moments, compressed_sensing_fit
)

from utilities.regression import algorithm1_fit

BASE = Path(__file__).resolve().parent


def load_sample_sizes(config_path, available_samples, method):
    """Read explicit sample counts and validate before fitting or writing results."""
    with Path(config_path).open() as stream:
        config = json.load(stream)
    if not isinstance(config, dict) or set(config) != {'sample_sizes'}:
        raise ValueError(f'{method} config must be an object containing only "sample_sizes"')
    ns = config['sample_sizes']
    if (not isinstance(ns, list) or not ns
            or any(type(n) is not int or n < 1 for n in ns)):
        raise ValueError('sample_sizes must be a nonempty list of positive integers')
    if len(set(ns)) != len(ns):
        raise ValueError('sample_sizes must not contain duplicate counts')
    if max(ns) > available_samples:
        raise ValueError(f'{method} config needs {max(ns)} samples but only '
                         f'{available_samples} available')
    return sorted(ns)


def load_ls_sample_sizes(config_path, available_samples):
    return load_sample_sizes(config_path, available_samples, "LS")


def sizes(m: int, factors: list[float]) -> list[int]:
    """Round fractional target sample counts UP to valid integer counts."""
    return [math.ceil(f*m - 1e-12) for f in factors]


def one_curve(y, u, indices, ns, method, selection, seed=None, verbose=False, cs_solver="lasso",
              models_dir=None, output_transform="identity", alg1=False, cv_seed=2026):
    """Evaluate nested sample sizes, reusing a single maximal design matrix."""
    if selection == 'first':
        subset = np.arange(max(ns), dtype=int)
    elif selection == 'random':
        subset = np.random.default_rng(seed).choice(len(u), size=max(ns), replace=False)
    else:
        raise ValueError('Unknown selection method')

    psi = design_matrix(y[subset], indices)
    b = u[subset]
    rows = []
    for n in ns:
        a_n, b_n = psi[:n, :], b[:n]
        if method == 'ls':
            c, rank = least_squares_fit(a_n, b_n)
            diagnostics = {'rank': rank}
        elif method == 'cs':
            diagnostics = {'solver': cs_solver}
            if alg1:
                c, delta, cv = algorithm1_fit(a_n, b_n, cs_solver, cv_seed)
                diagnostics.update(cv)
            else:
                c, delta, info = compressed_sensing_fit(a_n, b_n, solver=cs_solver)
            diagnostics['delta'] = delta
        else:
            raise ValueError('Unknown method')
        if selection == 'first' and models_dir is not None:
            model_dir = Path(models_dir)
            model_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                model_dir / f'pce_{method}_first_N{n}.npz',
                coefficients=c, indices=indices, n=n, method=method,
                selection=selection, basis='orthonormal_legendre_uniform_minus1_1',
                output_transform=output_transform, **diagnostics,
            )
        mean, var = pce_moments(c)
        row = dict(method=method, selection=selection,
                   replicate=-1 if seed is None else seed,
                   n=n, n_over_m=n / len(indices),
                   mean=mean, variance=var,
                   residual_norm=float(np.linalg.norm(a_n @ c - b_n)),
                   **diagnostics)
        rows.append(row)
        if verbose:
            if alg1 and method == 'cs':
                print(f'Algorithm 1 N={n}: Nr={cv["n_reconstruction"]}, '
                      f'Nv={cv["n_validation"]}, gamma_r={cv["gamma_r"]:.6g}, '
                      f'validation residual={cv["gamma_v"]:.6g}, full gamma={delta:.6g}',
                      flush=True)
            print(f'{method:2s} {selection:6s} N={n:5d} '
                  f'mean={mean:.9g} var={var:.9g} '
                  f'resid={row["residual_norm"]:.3g}', flush=True)
    return rows



def random_trial_envelope(rows, field, ns):
    """Pointwise mean/min/max across independent random selection trials.

    The original trials are kept in moments.csv; only their mean and
    their pointwise min-to-max range are plotted. These are NOT
    confidence intervals, standard deviations, or pooled LS estimates.
    """
    random_rows = [r for r in rows if r['selection'] == 'random']
    replicate_ids = {r['replicate'] for r in random_rows}
    count = len(replicate_ids)
    if count == 0:
        raise ValueError('No random trials to summarize')
    matrix = []
    for n in ns:
        selected = [r[field] for r in random_rows if r['n'] == n]
        if len(selected) != count:
            raise ValueError(f'Expected {count} random trials at N={n}; got {len(selected)}')
        matrix.append(selected)
    values = np.asarray(matrix, dtype=float)
    return values.mean(axis=1), values.min(axis=1), values.max(axis=1), count


def plot_curves(rows, m, ref_mean, ref_variance, fname, random_reps):
    method = rows[0]['method']
    first = sorted((r for r in rows if r['selection'] == 'first'), key=lambda r: r['n'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, field, ref, ylabel in zip(
        ax, ('mean', 'variance'), (ref_mean, ref_variance),
        ('E[u] from PCE', 'Var[u] from PCE')
    ):
        x = np.array([r['n_over_m'] for r in first])
        ns = [r['n'] for r in first]
        values = np.array([r[field] for r in first])
        axis.plot(x, values, 'o-', label='First N rows', lw=2, color='tab:blue')
        axis.axhline(ref, color='gray', linestyle='--', label='Empirical MC reference')
        if random_reps:
            avg, low, high, n_trials = random_trial_envelope(rows, field, ns)
            axis.fill_between(
                x, low, high, color='tab:orange', alpha=0.22,
                label=f'Random selections: min-max ({n_trials} trials)',
                linewidth=0, zorder=1,
            )
            axis.plot(x, avg, 's-', color='tab:orange', lw=2,
                      label=f'Random selections: mean ({n_trials} trials)',
                      zorder=3)
        axis.set_xlabel(f'N / M  (M={m})')
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    ax[0].legend(fontsize=7.6, loc='best')
    fig.suptitle(f'Problem 1: {"least squares" if method == "ls" else "BPDN (sparse)"} - mean and variance')
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def part2_comparison_table(rows, m, ref_var):
    """Pair LS and BPDN fits using the identical first-N samples in Part 2.

    This is a direct, per-N comparison, not the random-trial average from
    Part 1. For N < M, the LS estimates are minimum-norm solutions.
    """
    cs_rows = sorted((r for r in rows if r['method'] == 'cs' and
                      r['selection'] == 'first'), key=lambda r: r['n'])
    if not cs_rows:
        raise ValueError('Missing first-N BPDN rows for Part 2')
    ls_by_n = {r['n']: r for r in rows if r['method'] == 'ls' and
               r['selection'] == 'first'}
    combined = []
    for cs in cs_rows:
        n = cs['n']
        if n not in ls_by_n:
            raise ValueError(f'Missing first-N least-squares fit for N={n}')
        ls = ls_by_n[n]
        combined.append({
            'N': n, 'N_over_M': n / m,
            'ls_mean': ls['mean'], 'ls_variance': ls['variance'],
            'ls_variance_error_pct': 100 * (ls['variance']/ref_var - 1),
            'cs_mean': cs['mean'], 'cs_variance': cs['variance'],
            'cs_variance_error_pct': 100 * (cs['variance']/ref_var - 1),
            'cs_solver': cs.get('solver', 'spgl1'),
        })
    return combined


def plot_comparison(rows, ref_mean, ref_variance, fname, m):
    """Compare LS and BPDN at matching first-N sample sizes."""
    compared = part2_comparison_table(rows, m, ref_variance)
    x = np.array([r['N_over_M'] for r in compared])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, field, truth in zip(axs, ('mean', 'variance'), (ref_mean, ref_variance)):
        ax.plot(x, [r[f'ls_{field}'] for r in compared], 'o-',
                lw=2, label='Least squares (same first N)')
        ax.plot(x, [r[f'cs_{field}'] for r in compared], 's-',
                lw=2, label='Compressive sampling (BPDN)')
        ax.axhline(truth, ls='--', color='gray', label='Empirical MC reference')
        ax.set_xticks(x, [str(row['N']) for row in compared])
        ax.set_xlabel(f'Number of first-N sample pairs  (M = {m})')
        ax.set_ylabel('PCE ' + field)
        ax.grid(alpha=0.25)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    axs[0].legend(fontsize=8)
    fig.suptitle('Part 2: least squares vs compressive sampling (identical first-N samples)')
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def run(methods=('ls',), random_reps=0, random_seed=2026, output_dir=BASE/'results',
        cs_solver='lasso', ls_config=BASE/'configs'/'pce_ls_fitted_sample_size.json',
        data_dir=BASE/'data'/'hw5', degree=None, cs_config=None, log_count=False, alg1=False):
    output_dir = Path(output_dir)
    cs_only = set(methods) == {'cs'}
    if alg1 and 'cs' not in methods:
        raise ValueError('--alg1 requires a CS fit')
    if degree is None:
        degree = 2 if cs_only else 3
    if degree < 0:
        raise ValueError('degree must be nonnegative')
    y, u = load_samples(data_dir)
    output_transform = 'log10' if log_count else 'identity'
    if log_count:
        if np.any(u <= 0):
            raise ValueError('--log_count requires strictly positive counts for all paired draws')
        u = np.log10(u)
        print('Fitting log10(count). Reported moments and residuals are on the log10 scale.')
    ls_ns = load_ls_sample_sizes(ls_config, len(u)) if 'ls' in methods else None
    cs_ns = (load_sample_sizes(cs_config, len(u), 'CS')
             if 'cs' in methods and cs_config is not None else None)
    d = y.shape[1]
    p = degree
    idx = total_degree_indices(d, p)
    m = len(idx)
    output_dir.mkdir(parents=True, exist_ok=True)
    if 'cs' in methods and cs_ns is None:
        cs_ns = sizes(m, [0.2, 0.5, 0.9])
    ref_mean = float(np.mean(u))
    ref_var = float(np.var(u, ddof=0))
    print(f'd={d}, p={p}, M={m}, available paired samples={len(u)}')
    print(f'{len(u):,}-sample MC reference: mean={ref_mean:.10g}, variance={ref_var:.10g}')
    if not cs_only:
        np.savetxt(output_dir / 'multi_indices.csv', idx, fmt='%d', delimiter=',')
        np.savetxt(output_dir / 'mc_reference.csv', [[len(u), ref_mean, ref_var]],
                   delimiter=',', header='N,mean,variance', comments='')
    all_rows = []
    for method in methods:
        ns = ls_ns if method == 'ls' else cs_ns
        if len(u) < max(ns):
            raise ValueError(f'{method} needs {max(ns)} samples but only {len(u)} available.')
        print(f'{method} sample sizes: {ns}', flush=True)
        rows = one_curve(y, u, idx, ns, method, 'first', verbose=True, cs_solver=cs_solver,
                         models_dir=output_dir / 'models', output_transform=output_transform,
                         alg1=alg1, cv_seed=random_seed)
        if method == 'ls':
            for rep in range(random_reps):
                # Each replicate is a single uniformly random permutation prefix.
                rows.extend(one_curve(y, u, idx, ns, method, 'random',
                                      seed=random_seed + rep, verbose=True))
        all_rows.extend(rows)
        if not cs_only:
            plot_curves(rows, m, ref_mean, ref_var, output_dir / f'{method}_convergence.png',
                        random_reps=random_reps if method == 'ls' else 0)
    if cs_only:
        return all_rows
    if 'cs' in methods and 'ls' in methods:
        # A fair Part 2 comparison needs LS and CS at exactly the same N.
        # Reuse available LS fits and compute missing configured CS baselines.
        available_ls_n = {r['n'] for r in all_rows if
                          r['method'] == 'ls' and r['selection'] == 'first'}
        missing_ls_n = [n for n in cs_ns if n not in available_ls_n]
        if missing_ls_n:
            print(f'Part 2 paired first-N LS baselines: {missing_ls_n}', flush=True)
            all_rows.extend(one_curve(y, u, idx, missing_ls_n, 'ls', 'first',
                                      verbose=True, models_dir=output_dir / 'models',
                                      output_transform=output_transform))
        comparison = part2_comparison_table(all_rows, m, ref_var)
        with (output_dir/'part2_comparison.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        plot_comparison(all_rows, ref_mean, ref_var, output_dir/'ls_vs_cs.png', m)
    if all_rows:
        keys = list(dict.fromkeys(k for row in all_rows for k in row))
        with (output_dir/'moments.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_rows)

        # Export the same pointwise mean/min/max statistics shown as the
        # square-marked curves and shaded range in Figure 1.
        rand_rows = [r for r in all_rows if r['method'] == 'ls' and
                     r['selection'] == 'random']
        if rand_rows:
            ns = sorted({r['n'] for r in rand_rows})
            mu_avg, mu_min, mu_max, reps = random_trial_envelope(rand_rows, 'mean', ns)
            var_avg, var_min, var_max, _ = random_trial_envelope(rand_rows, 'variance', ns)
            with (output_dir/'random_envelope.csv').open('w', newline='') as fp:
                writer = csv.writer(fp)
                writer.writerow(['N', 'N_over_M', 'trials', 'mean_avg', 'mean_min',
                                 'mean_max', 'variance_avg', 'variance_min', 'variance_max'])
                for i, n in enumerate(ns):
                    writer.writerow([n, n/m, reps, mu_avg[i], mu_min[i], mu_max[i],
                                     var_avg[i], var_min[i], var_max[i]])
    return all_rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['ls', 'cs', 'both'], default='ls')
    parser.add_argument('--random-reps', type=int, default=0,
                        help='Number of random LS trials (plot mean and min-max band; default: 0, disabled)')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--data-dir', type=Path, default=BASE/'data'/'hw5',
                        help='Folder containing paired y_samples/u_samples MAT or CSV files')
    parser.add_argument('--output-dir', type=Path, default=BASE/'results',
                        help='Destination for models, statistics, and plots')
    parser.add_argument('--degree', type=int,
                        help='Total polynomial degree (default: 2 for cs, 3 for ls or both)')
    parser.add_argument('--ls-config', type=Path,
                        default=BASE/'configs'/'pce_ls_fitted_sample_size.json',
                        help='JSON file containing LS sample_sizes (also used for random LS trials)')
    parser.add_argument('--cs-config', type=Path,
                        help='JSON CS sample_sizes; omitted: N/M ratios 0.2, 0.5, 0.9')
    parser.add_argument('--cs-solver', choices=['spgl1', 'lasso'], default='lasso',
                        help='CS solver: scikit-learn Lasso by default; SPGL1 remains optional')
    parser.add_argument('--log_count', action='store_true',
                        help='Fit log10(count) for positive outputs (default: fit raw outputs)')
    parser.add_argument('--alg1', action='store_true',
                        help='Select the CS residual tolerance by Algorithm 1 cross-validation')
    args = parser.parse_args()
    requested = ('ls', 'cs') if args.method == 'both' else (args.method,)
    try:
        run(methods=requested, random_reps=args.random_reps, random_seed=args.seed,
            cs_solver=args.cs_solver, ls_config=args.ls_config,
            data_dir=args.data_dir, output_dir=args.output_dir, degree=args.degree,
            cs_config=args.cs_config, log_count=args.log_count, alg1=args.alg1)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')

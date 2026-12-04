"""Sparse PCE of the occultation count and its Sobol indices.

Follows Hadigol, Maute & Doostan (2015): orthonormal Legendre basis of total
degree p on the standard uniform inputs xi in [-1, 1], coefficients by basis
pursuit denoising (BPDN), accuracy checked on held-out draws, and Sobol
indices read from the coefficients (Sudret 2008).

Inputs:
    <draw_dir>/design.csv   xi_* columns (one per input), indexed by draw
    <occ_dir>/counts.csv    n_events, indexed by draw

Outputs (in <out_dir>):
    pce_p<p>.npz            coefficients, multi-indices, input names, settings
    sobol_p<p>.csv          first-order and total Sobol index of each input
    summary_p<p>.json       sample sizes, validation error, moments, sparsity
    sobol_p<p>.png          bar chart of the indices
    convergence_p<p>.csv    validation error and total indices vs N (optional)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utilities import total_degree_indices, design_matrix, compressed_sensing_fit, pce_moments


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(draw_dir, occ_dir, output='n_events'):
    """Pair each draw's standard uniform inputs with its occultation count.

    Draws without a count (failed mesh or simulation) are dropped.

    Args:
        draw_dir (str | Path): Output directory of generate_meshes.
        occ_dir (str | Path): Directory containing counts.csv.
        output (str, optional): Column of counts.csv to model. Defaults to
            'n_events'.

    Returns:
        tuple[np.ndarray, np.ndarray, list[str], np.ndarray]: xi (N, d) on
            [-1, 1], u (N,), input names (d,), and draw indices (N,), sorted
            by draw.
    """
    design = pd.read_csv(Path(draw_dir) / 'design.csv', index_col='draw')
    counts = pd.read_csv(Path(occ_dir) / 'counts.csv', index_col='draw')
    xi_cols = [c for c in design.columns if c.startswith('xi_')]
    data = design[xi_cols].join(counts[[output]], how='inner').dropna().sort_index()
    names = [c[3:] for c in xi_cols]
    return (data[xi_cols].to_numpy(float), data[output].to_numpy(float),
            names, data.index.to_numpy())


def split(n, n_valid):
    """Train on the first draws and validate on the last ones.

    Draws are independent random samples, so this is a random split; keeping
    the last draws for validation lets the training set grow as draws are
    added without changing it.

    Args:
        n (int): Number of draws.
        n_valid (int | float): Validation draws, as a count or a fraction.

    Returns:
        tuple[np.ndarray, np.ndarray]: Training and validation positions.
    """
    nv = int(round(n_valid * n)) if n_valid < 1 else int(n_valid)
    if not 0 < nv < n:
        raise ValueError(f'Need 0 < n_valid < {n}; got {nv}.')
    return np.arange(n - nv), np.arange(n - nv, n)


# ---------------------------------------------------------------------------
# PCE
# ---------------------------------------------------------------------------

def sobol_indices(c, indices, names):
    """First-order and total Sobol indices from orthonormal PCE coefficients.

    With an orthonormal basis the variance is the sum of squared coefficients
    of all non-constant terms. The first-order index of input k sums the terms
    that depend on k alone; the total index sums every term that involves k.

    Args:
        c (np.ndarray): Coefficients, shape (M,).
        indices (np.ndarray): Multi-indices, shape (M, d).
        names (list[str]): Input names, length d.

    Returns:
        pd.DataFrame: Columns first and total, indexed by input name, sorted by
            total index (largest first).
    """
    c = np.asarray(c, float)
    active = indices > 0
    nonconst = active.any(axis=1)
    var = np.sum(c[nonconst] ** 2)
    first = np.array([np.sum(c[active[:, k] & (active.sum(axis=1) == 1)] ** 2)
                      for k in range(indices.shape[1])]) / var
    total = np.array([np.sum(c[active[:, k]] ** 2)
                      for k in range(indices.shape[1])]) / var
    return (pd.DataFrame({'first': first, 'total': total}, index=names)
            .rename_axis('input').sort_values('total', ascending=False))


def fit(xi, u, indices, solver='spgl1', debias=True, rel_threshold=1e-8):
    """BPDN fit of the PCE coefficients, optionally debiased.

    The l1 penalty that selects the sparse set of terms also shrinks the
    retained coefficients towards zero, which biases the variance and the Sobol
    indices (smaller terms are shrunk proportionally more). Debiasing refits
    the retained terms by least squares, keeping BPDN's choice of terms but not
    its shrinkage. It is skipped if more terms are retained than half the
    samples, where the refit would be poorly conditioned.

    Args:
        xi (np.ndarray): Standard uniform inputs, shape (N, d).
        u (np.ndarray): Outputs, shape (N,).
        indices (np.ndarray): Multi-indices, shape (M, d).
        solver (str, optional): Solver passed to compressed_sensing_fit.
            Defaults to 'spgl1'.
        debias (bool, optional): Refit the retained terms by least squares.
            Defaults to True.
        rel_threshold (float, optional): Coefficients below this fraction of
            the largest are treated as zero. Defaults to 1e-8.

    Returns:
        tuple[np.ndarray, float]: Coefficients (M,) and the BPDN tolerance.
    """
    psi = design_matrix(xi, indices)
    c, delta, _ = compressed_sensing_fit(psi, u, solver=solver)
    c = np.asarray(c, float)
    if debias:
        support = np.abs(c) > rel_threshold * np.abs(c).max()
        support[np.all(indices == 0, axis=1)] = True        # always keep the mean
        if support.sum() <= len(u) // 2:
            c = np.zeros_like(c)
            c[support] = np.linalg.lstsq(psi[:, support], u, rcond=None)[0]
    return c, float(delta)


def relative_error(xi, u, c, indices):
    """Relative l2 error of the PCE on a set of draws (Hadigol et al. Eq. 28)."""
    return float(np.linalg.norm(design_matrix(xi, indices) @ c - u) / np.linalg.norm(u))


def plot_sobol(sobol, fname, title):
    """Bar chart of first-order and total Sobol indices."""
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    x = np.arange(len(sobol))
    ax.bar(x - 0.2, sobol['total'], 0.4, label='Total')
    ax.bar(x + 0.2, sobol['first'], 0.4, label='First order')
    ax.set_xticks(x, sobol.index, rotation=45, ha='right')
    ax.set_ylabel('Sobol index')
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def run(draw_dir, occ_dir, out_dir, p=2, n_valid=0.2, solver='spgl1',
        output='n_events', convergence=None, debias=True):
    """Fit the sparse PCE, validate it, and compute Sobol indices.

    Args:
        draw_dir (str | Path): Output directory of generate_meshes.
        occ_dir (str | Path): Directory containing counts.csv.
        out_dir (str | Path): Directory for the results.
        p (int, optional): Total polynomial degree. Defaults to 2.
        n_valid (int | float, optional): Validation draws (count or fraction),
            taken from the end of the draw list. Defaults to 0.2.
        solver (str, optional): BPDN solver. Defaults to 'spgl1'.
        output (str, optional): Column of counts.csv to model. Defaults to
            'n_events'.
        convergence (list[int], optional): Training sizes at which to refit
            using the first N training draws, to check that the validation
            error and Sobol indices have settled. Defaults to None (skip).
        debias (bool, optional): Least-squares refit of the terms BPDN
            retains (see fit). Defaults to True.

    Returns:
        tuple[np.ndarray, pd.DataFrame, dict]: Coefficients, Sobol indices and
            summary.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xi, u, names, draws = load_data(draw_dir, occ_dir, output)
    d = xi.shape[1]
    idx = np.asarray(total_degree_indices(d, p))
    tr, va = split(len(u), n_valid)
    print(f'd={d}, p={p}, M={len(idx)}, draws={len(u)} '
          f'(train {len(tr)}, validate {len(va)})', flush=True)

    c, delta = fit(xi[tr], u[tr], idx, solver, debias)
    err = relative_error(xi[va], u[va], c, idx)
    mean, var = pce_moments(c)
    sobol = sobol_indices(c, idx, names)

    summary = dict(p=p, d=d, M=len(idx), n_train=len(tr), n_valid=len(va),
                   output=output, solver=solver, debias=debias, delta=delta,
                   validation_rel_error=err,
                   train_rel_error=relative_error(xi[tr], u[tr], c, idx),
                   pce_mean=float(mean), pce_variance=float(var),
                   sample_mean=float(u.mean()), sample_variance=float(u.var()),
                   n_nonzero=int(np.sum(np.abs(c) > 1e-8 * np.abs(c).max())),
                   first_draw=int(draws[0]), last_draw=int(draws[-1]))
    print(f'validation relative error = {err:.3%}; '
          f'nonzero coefficients = {summary["n_nonzero"]} / {len(idx)}', flush=True)
    print(sobol.round(4).to_string(), flush=True)

    np.savez_compressed(out_dir / f'pce_p{p}.npz', coefficients=c, indices=idx,
                        names=np.array(names), p=p, delta=delta, output=output,
                        basis='orthonormal_legendre_uniform_minus1_1',
                        train_draws=draws[tr], valid_draws=draws[va])
    sobol.to_csv(out_dir / f'sobol_p{p}.csv')
    with (out_dir / f'summary_p{p}.json').open('w') as f:
        json.dump(summary, f, indent=2)
    plot_sobol(sobol, out_dir / f'sobol_p{p}.png',
               f'Sobol indices of {output} (p={p}, N={len(tr)}, '
               f'validation error {err:.1%})')

    if convergence:
        rows = []
        for n in sorted(n for n in convergence if n <= len(tr)):
            cn, dn = fit(xi[tr[:n]], u[tr[:n]], idx, solver, debias)
            sn = sobol_indices(cn, idx, names)['total']
            rows.append(dict(n_train=n, validation_rel_error=relative_error(
                xi[va], u[va], cn, idx), delta=dn, **sn.to_dict()))
            print(f'N={n:5d}: validation error {rows[-1]["validation_rel_error"]:.3%}',
                  flush=True)
        pd.DataFrame(rows).to_csv(out_dir / f'convergence_p{p}.csv', index=False)

    return c, sobol, summary


if __name__ == '__main__':
    run(draw_dir='/Users/zael5647/pce_project/data/project/meshes/generated',
        occ_dir='/Users/zael5647/pce_project/data/project/occultations',
        out_dir='/Users/zael5647/pce_project/data/project/pce',
        p=2, n_valid=0.2, convergence=[100, 200, 300])
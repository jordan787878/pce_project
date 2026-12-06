"""Total Sobol indices as a function of one input, in the style of Hadigol et al.
(2015), Fig. 5.

For each value of the chosen input (e.g. R/a), that input is fixed and the PCE
is recombined exactly in the remaining inputs: with an orthonormal Legendre
basis, fixing input k at xi_k multiplies each term by psi_{alpha_k}(xi_k), and
terms that then share the same remaining multi-index are summed. Sobol indices
of the recombined PCE give the share of the remaining variance due to each
other input *at that value* of the fixed input. No new simulations are needed.

Inputs:
    <pce_dir>/pce_<tag>.npz     coefficients, multi-indices, names (fit_pce.py)
    <draw_dir>/design.json      parameter bounds (generate_meshes.py)

Outputs (in <pce_dir>):
    conditional_sobol_<tag>_<input>.csv   total indices vs the fixed input
    conditional_sobol_<tag>.png           one panel per fixed input
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import legendre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reference palette (categorical slots 1-6, light mode) and chart ink.
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
DASHES = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
OTHER = '#c2c2c2'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'

LABELS = {'R_a': 'R/a', 'T_P': 'T/P', 'inc': 'i', 'ba_A': 'b_A/a_A',
          'cb_A': 'c_A/b_A', 'a_B': 'a_B', 'ba_B': 'b_B/a_B', 'cb_B': 'c_B/b_B',
          'theta': 'θ', 'phi': 'φ', 's': 's', 'tau': 'τ', 'k': 'k',
          'eps1': 'ε₁', 'alpha0': 'α₀', 'delta0': 'δ₀', 'W0': 'W₀'}


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def legendre_orthonormal(n, x):
    """Orthonormal Legendre polynomial of degree n for uniform xi on [-1, 1].

    psi_n = sqrt(2n + 1) P_n, so that E[psi_n^2] = 1 under the uniform density.

    Args:
        n (int): Degree.
        x (float | np.ndarray): Point(s) in [-1, 1].

    Returns:
        float | np.ndarray: psi_n(x).
    """
    return np.sqrt(2 * n + 1) * legendre.legval(x, [0] * n + [1])


def fix_input(c, indices, k, xi_k):
    """Recombine a PCE with input k fixed at xi_k.

    Args:
        c (np.ndarray): Coefficients, shape (M,).
        indices (np.ndarray): Multi-indices, shape (M, d).
        k (int): Column of the input to fix.
        xi_k (float): Value of that input's standard uniform variable.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coefficients and multi-indices of the PCE
            in the remaining inputs (column k is all zeros).
    """
    weights = np.array([legendre_orthonormal(n, xi_k) for n in indices[:, k]])
    reduced = indices.copy()
    reduced[:, k] = 0
    unique, inverse = np.unique(reduced, axis=0, return_inverse=True)
    return np.bincount(inverse.ravel(), weights=c * weights), unique


def total_indices(c, indices):
    """Total Sobol indices from orthonormal PCE coefficients.

    Args:
        c (np.ndarray): Coefficients, shape (M,).
        indices (np.ndarray): Multi-indices, shape (M, d).

    Returns:
        np.ndarray: Total index of each input, shape (d,).
    """
    active = indices > 0
    var = np.sum(c[active.any(axis=1)] ** 2)
    return np.array([np.sum(c[active[:, j]] ** 2) for j in range(indices.shape[1])]) / var


def conditional_sobol(pce_file, design_json, fixed, n_points=60):
    """Total Sobol indices of the other inputs with one input fixed.

    Args:
        pce_file (str | Path): pce_<tag>.npz written by fit_pce.py.
        design_json (str | Path): design.json written by generate_meshes.py.
        fixed (str): Name of the input to fix, e.g. 'R_a'.
        n_points (int, optional): Number of values of the fixed input.
            Defaults to 60.

    Returns:
        pd.DataFrame: Total index of each other input (columns) at each value
            of the fixed input (index, physical units).
    """
    model = np.load(pce_file, allow_pickle=True)
    c, indices = model['coefficients'], model['indices']
    names = [str(n) for n in model['names']]
    with open(design_json) as f:
        lo, hi = json.load(f)['bounds'][fixed]
    k = names.index(fixed)
    xi = np.linspace(-1.0, 1.0, n_points)
    rows = []
    for x in xi:
        ck, ik = fix_input(c, indices, k, x)
        rows.append(np.delete(total_indices(ck, ik), k))
    others = [n for n in names if n != fixed]
    table = pd.DataFrame(rows, columns=others, index=lo + 0.5 * (xi + 1.0) * (hi - lo))
    table.index.name = fixed
    return table


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(tables, fname, n_highlight=6, ylim=(1e-3, 1.0)):
    """Plot total indices vs each fixed input, one panel per table.

    The n_highlight inputs with the largest index anywhere in the figure get
    a categorical color and dash each (the same input keeps the same color and
    dash in every panel); the rest are drawn as thin gray lines.

    Args:
        tables (dict[str, pd.DataFrame]): Output of conditional_sobol, keyed by
            the fixed input.
        fname (str | Path): Output image path.
        n_highlight (int, optional): Number of inputs to highlight (<= 6).
            Defaults to 6.
        ylim (tuple[float, float], optional): Log y-axis limits. Defaults to
            (1e-3, 1).
    """
    peak = pd.concat([t.max() for t in tables.values()], axis=1).max(axis=1)
    top = list(peak.sort_values(ascending=False).index[:n_highlight])
    style = {n: (SERIES[j], DASHES[j]) for j, n in enumerate(top)}

    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables) + 1.6, 4.0),
                             constrained_layout=True, squeeze=False)
    for ax, (fixed, table) in zip(axes[0], tables.items()):
        for name in table.columns:                      # gray context first
            if name not in style:
                ax.plot(table.index, table[name], color=OTHER, lw=0.9, zorder=1)
        for name in top:                                # highlighted on top
            if name in table.columns:
                color, dash = style[name]
                ax.plot(table.index, table[name], color=color, ls=dash, lw=2.0,
                        zorder=3, label=LABELS.get(name, name))
        ax.set_yscale('log')
        ax.set_ylim(*ylim)
        ax.set_xlim(table.index.min(), table.index.max())
        ax.set_xlabel(f'{LABELS.get(fixed, fixed)} (fixed)', color=INK2)
        ax.set_ylabel('total Sobol index', color=INK2)
        ax.grid(True, which='major', color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, which='both')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#c2c2c2')

    
    handles = [plt.Line2D([], [], color=style[n][0], ls=style[n][1], lw=2.0) for n in top]
    labels = [LABELS.get(n, n) for n in top]
    handles.append(plt.Line2D([], [], color=OTHER, lw=0.9))
    labels.append('other inputs')
    fig.legend(handles, labels, loc='outside right center', frameon=False,
               labelcolor=INK)
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def run(pce_dir, draw_dir, tag='p2_log_aug', fixed=('R_a', 'T_P'), n_points=60):
    """Compute and plot conditional total Sobol indices.

    Args:
        pce_dir (str | Path): Directory with pce_<tag>.npz (fit_pce.py output).
        draw_dir (str | Path): Directory with design.json.
        tag (str, optional): Fit tag. Defaults to 'p2_log_aug'.
        fixed (tuple[str], optional): Inputs to fix, one panel each. Defaults
            to ('R_a', 'T_P').
        n_points (int, optional): Values per fixed input. Defaults to 60.

    Returns:
        dict[str, pd.DataFrame]: The conditional index tables.
    """
    if isinstance(fixed, str):
        fixed = (fixed,)
    pce_dir = Path(pce_dir)
    tables = {}
    for name in fixed:
        tables[name] = conditional_sobol(pce_dir / f'pce_{tag}.npz',
                                         Path(draw_dir) / 'design.json', name, n_points)
        tables[name].to_csv(pce_dir / f'conditional_sobol_{tag}_{name}.csv')
    plot(tables, f'data/project/pce/inds/fixed_{str(fixed)}.png')
    return tables


# region Plot
## hold R/a
# run(pce_dir='/Users/zael5647/pce_project/data/project/pce',
#     draw_dir='/Users/zael5647/pce_project/data/project/meshes/generated',
#     tag='p2_log_aug', fixed='R_a')

run(pce_dir='/Users/zael5647/pce_project/data/project/pce',
    draw_dir='/Users/zael5647/pce_project/data/project/meshes/generated',
    tag='p2_log_aug', fixed='T_P')
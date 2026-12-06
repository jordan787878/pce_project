"""PCE coefficient magnitudes against basis index, in the style of the PCE
lecture slide.

Reads the first-N models saved by fit_pce.py (models_<tag>/pce_cs_first_N*.npz)
and plots |c_j| against basis index (log-log): the largest-N model as the
reference (black squares) and the smallest-N model for comparison (red dots).
Coefficients that are exactly zero cannot be drawn on a log axis and are
omitted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_models(models_dir):
    """First-N models sorted by N: list of (n, |coefficients|)."""
    models = []
    for path in Path(models_dir).glob('pce_*_first_N*.npz'):
        with np.load(path, allow_pickle=False) as m:
            models.append((int(m['n']), np.abs(m['coefficients'])))
    if not models:
        raise ValueError(f'No first-N models in {models_dir}')
    return sorted(models, key=lambda t: t[0])


def plot(models_dir, fname):
    models = load_models(models_dir)
    (n_small, c_small), (n_big, c_big) = models[0], models[-1]
    j = np.arange(1, len(c_big) + 1)                  # 1-based, constant first

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    ax.scatter(j, c_big, s=22, marker='s', facecolors='none', edgecolors='black',
               linewidths=0.9, label=f'Reference (N = {n_big})', zorder=2)
    ax.scatter(j, c_small, s=8, color='red', label=f'N = {n_small}', zorder=3)
    ax.set(xscale='log', yscale='log', xlabel='Index of chaos basis',
           ylabel='Chaos coefficient |c_j|')
    ax.grid(True, which='major', color='#e7e7e7', lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=9)
    fig.savefig(fname, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    pce_dir = Path('/Users/zael5647/pce_project/data/project/pce')
    plot(models_dir=pce_dir / 'models_p2_log_aug',
         fname=pce_dir / 'evaluation_p2_log_aug' / 'coefficients.png')
"""Compare PCE predictions for Arrokoth against the truth simulations."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/Users/zael5647/pce_project')
PRED_FILE = ROOT / 'results' / 'predictions' / 'arrokoth_lsN684.csv'
OUT_DIR = ROOT / 'results' / 'predictions'

# Truth simulations: occultation events per orbit at each R/a
TRUTH = {0.05: 6778, 0.15: 20344, 0.3: 42626, 0.5: 83192, 0.8: 191022}


def compare(pred_file):
    pred = pd.read_csv(pred_file)
    table = pd.DataFrame({'R_a': pred['physical_R_a'], 'prediction': pred['prediction']})
    table['truth'] = table['R_a'].map(TRUTH)
    table['ratio'] = table['prediction'] / table['truth']
    table['error_dex'] = np.log10(table['ratio'])
    return table


def plot(table, fname):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    ax.plot(table['R_a'], table['prediction'], color='red', marker='o', ms=5, lw=1.5,
            label='PCE prediction')
    ax.scatter(table['R_a'], table['truth'], s=40, marker='s', facecolors='none',
               edgecolors='black', linewidths=1.2, label='Truth simulation', zorder=3)
    ax.set(xscale='log', yscale='log', xlabel='R/a', ylabel='Occultation events per orbit')
    ax.grid(True, which='major', color='#e7e7e7', lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(fname, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    table = compare(PRED_FILE)
    rmse = np.sqrt(np.mean(table['error_dex'] ** 2))
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f'\nRMSE = {rmse:.3f} dex (factor {10 ** rmse:.2f})')
    # table.to_csv(OUT_DIR / f'{PRED_FILE.stem}_vs_truth.csv', index=False)
    plot(table, OUT_DIR / f'{PRED_FILE.stem}_vs_truth.png')
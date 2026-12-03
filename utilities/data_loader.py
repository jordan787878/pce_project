"""Loading the homework MATLAB data files."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat


def load_samples(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load paired input points y (n, d) and scalar QoI u (n,).

    The actual provided datasets have 30,000 pairs, even though the homework
    document describes 2,500. Do not silently discard the additional rows.
    """
    root = Path(data_dir)
    inputs = loadmat(root / 'y_samples.mat')['y_samples']
    outputs = loadmat(root / 'u_samples.mat')['u_samples']
    y = np.asarray(inputs, dtype=np.float64)
    u = np.asarray(outputs, dtype=np.float64).reshape(-1)
    if y.ndim != 2 or u.ndim != 1 or y.shape[0] != len(u):
        raise ValueError('Expected matched y_samples (n,d), u_samples (n,1).')
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(u)):
        raise ValueError('Data contain non-finite samples.')
    if np.any(np.abs(y) > 1.0 + 1e-12):
        raise ValueError('Legendre PCE requires inputs on [-1, 1].')
    return y, u

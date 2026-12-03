"""Exact coefficient-based Sobol' analysis for independent uniform inputs."""
import numpy as np
from .polynomials import orthonormal_legendre


def validate_pce(coefficients, indices):
    c = np.asarray(coefficients, dtype=float)
    raw = np.asarray(indices)
    if (c.ndim != 1 or not len(c) or raw.ndim != 2 or len(raw) != len(c)
            or not np.all(np.isfinite(c)) or not np.all(np.isfinite(raw))
            or np.any(raw < 0) or not np.all(raw == np.floor(raw))):
        raise ValueError('Expected finite coefficients and matching nonnegative integer indices')
    idx = raw.astype(np.int64)
    if len(np.unique(idx, axis=0)) != len(idx):
        raise ValueError('Polynomial multi-indices must be unique')
    return c, idx


def sobol_indices(coefficients, indices):
    """Return mean, variance, first-order and total-order Sobol' indices.

    A constant model has undefined sensitivity: return NaN indices, not zero.
    The constant term may appear anywhere or be absent (zero mean).
    """
    c, idx = validate_pce(coefficients, indices)
    active = idx > 0
    nonconstant = np.any(active, axis=1)
    energy = c ** 2
    variance = float(np.sum(energy[nonconstant]))
    first = np.full(idx.shape[1], np.nan)
    total = first.copy()
    if variance > 0:
        only_one = np.sum(active, axis=1) == 1
        first = np.sum(energy[:, None] * (active & only_one[:, None]), axis=0) / variance
        total = np.sum(energy[:, None] * active, axis=0) / variance
    return dict(mean=float(np.sum(c[~nonconstant])), variance=variance,
                first_order=first, total_order=total)


def sliced_sobol_indices(coefficients, indices, dimension, values):
    """Fix a zero-based dimension; aggregate reduced coefficients before squaring.

    Remaining inputs retain their original independent uniform distributions.
    values are standardized coordinates in [-1, 1].
    """
    c, idx = validate_pce(coefficients, indices)
    if idx.shape[1] < 2 or not 0 <= dimension < idx.shape[1]:
        raise ValueError('Slicing requires at least two inputs and a valid dimension')
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.all(np.isfinite(values))
            or np.any(np.abs(values) > 1)):
        raise ValueError('Slice values must be a nonempty finite vector on [-1, 1]')
    remaining = np.delete(np.arange(idx.shape[1]), dimension)
    reduced, inverse = np.unique(idx[:, remaining], axis=0, return_inverse=True)
    legendre = orthonormal_legendre(int(idx[:, dimension].max()), values)
    reduced_c = np.zeros((len(reduced), len(values)))
    np.add.at(reduced_c, inverse, c[:, None] * legendre[idx[:, dimension]])
    results = [sobol_indices(reduced_c[:, i], reduced) for i in range(len(values))]
    return dict(values=values, remaining_dimensions=remaining,
                mean=np.array([r['mean'] for r in results]),
                variance=np.array([r['variance'] for r in results]),
                first_order=np.array([r['first_order'] for r in results]),
                total_order=np.array([r['total_order'] for r in results]))

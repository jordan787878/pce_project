"""Python equivalents of nD_polynomial_array.m, my_legendre_1d.m, piset.m.

Convention: each 1-D Legendre polynomial is orthonormal with respect to the
probability density 1/2 on [-1, 1], NOT Lebesgue measure. Therefore
phi_k(x) = sqrt(2*k+1) * P_k(x), and phi_0(x) = 1.
"""
import math
import itertools
import numpy as np


def total_degree_indices(d: int, p: int) -> np.ndarray:
    """Return all exponent vectors |alpha| <= p, MATLAB-equivalent order.

    Rows start with the constant basis. For each degree, the ordering follows
    nD_polynomial_array.m, including the final reversal of the columns.
    """
    if d < 1 or p < 0:
        raise ValueError('d must be >=1 and p must be >=0.')
    zero = np.zeros(d, dtype=np.int32)
    rows = [zero]
    if d == 1:
        rows += [np.array([k], dtype=np.int32) for k in range(1, p + 1)]
        return np.stack(rows)

    for order in range(1, p + 1):
        # Translation of the MATLAB "stars and bars" implementation.
        t = np.arange(1, d, dtype=np.int32)  # t(1),...,t(d-1)
        while True:
            alpha = np.empty(d, dtype=np.int32)
            alpha[0] = t[0] - 1
            alpha[1:-1] = np.diff(t) - 1
            alpha[-1] = d + order - t[-1] - 1
            rows.append(alpha[::-1].copy())
            if t[0] == order + 1:
                break
            if t[-1] < d - 1 + order:
                t[-1] += 1
            else:
                j = d - 2
                while t[j] == (j + 1) + order:
                    j -= 1
                t[j] += 1
                for k in range(j + 1, d - 1):
                    t[k] = t[j] + (k - j)
    indices = np.stack(rows)
    expected = math.comb(d + p, p)
    if indices.shape != (expected, d):
        raise AssertionError(f'Incorrect index shape: {indices.shape}, expected {expected}.')
    return indices


def orthonormal_legendre(p: int, x: np.ndarray) -> np.ndarray:
    """Evaluate phi_0,..,phi_p at any array x; return shape (p+1,*x.shape)."""
    x = np.asarray(x, dtype=float)
    out = np.empty((p + 1,) + x.shape, dtype=float)
    out[0] = 1.0
    if p >= 1:
        out[1] = x
    for k in range(2, p + 1):
        out[k] = ((2*k - 1)*x*out[k-1] - (k - 1)*out[k-2])/k
    for k in range(1, p + 1):
        out[k] *= np.sqrt(2*k + 1)
    return out


def design_matrix(y: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Psi[i,j] = prod_k phi_{alpha[j,k]}(y[i,k]), vectorized over samples.

    This is the batched counterpart of repeatedly calling piset in MATLAB.
    """
    y = np.asarray(y, dtype=float)
    indices = np.asarray(indices, dtype=np.int32)
    if y.ndim != 2 or indices.ndim != 2 or y.shape[1] != indices.shape[1]:
        raise ValueError('y must be (n,d) and indices must be (n_basis,d).')
    n, d = y.shape
    p = int(indices.max(initial=0))
    leg = orthonormal_legendre(p, y)
    psi = np.ones((n, len(indices)), dtype=np.float64)
    # Loop only over variables and nonzero exponent entries (low total order).
    for k in range(d):
        col = indices[:, k]
        nonzero = np.flatnonzero(col)
        if len(nonzero):
            psi[:, nonzero] *= leg[col[nonzero], :, k].T
    return psi


def augmented_indices(names, p, high=None, cross_total=None):
    """Total-degree basis enriched with high-degree terms in selected inputs.

    Starts from all multi-indices of total degree <= p, then adds univariate
    terms up to high[name] in each selected input and the pairwise products of
    those terms up to total degree cross_total. This captures strongly
    nonlinear dependence on a few inputs (e.g. a count that scales like a power
    of R/a) without the full growth of a higher total degree in every input.

    Args:
        names (list[str]): Input names, length d.
        p (int): Total degree of the base set.
        high (dict[str, int], optional): Maximum univariate degree for selected
            inputs, e.g. {'R_a': 8, 'T_P': 6}. Defaults to None (base set only).
        cross_total (int, optional): Maximum total degree of products between
            the selected inputs. Defaults to the largest value in high.

    Returns:
        np.ndarray: Multi-indices, shape (M, d), constant term first.
    """
    d = len(names)
    idx = {tuple(a) for a in np.asarray(total_degree_indices(d, p))}
    high = high or {}
    if len(set(names)) != len(names):
        raise ValueError('Input names must be unique')
    missing = sorted(set(high)-set(names))
    if missing:
        raise ValueError(f'Enrichment inputs missing from data: {missing}')
    if any(type(value) is not int or value < 1 for value in high.values()):
        raise ValueError('Enrichment degrees must be positive integers')
    if not high:
        return total_degree_indices(d, p)
    ks = [names.index(n) for n in high]
    cross_total = cross_total or (max(high.values()) if high else p)
    for n, k in zip(high, ks):
        for j in range(1, high[n] + 1):
            a = [0] * d
            a[k] = j
            idx.add(tuple(a))
    for (n1, k1), (n2, k2) in itertools.combinations(zip(high, ks), 2):
        for j1 in range(1, high[n1] + 1):
            for j2 in range(1, high[n2] + 1):
                if j1 + j2 <= cross_total:
                    a = [0] * d
                    a[k1], a[k2] = j1, j2
                    idx.add(tuple(a))
    return np.array(sorted(idx, key=lambda a: (sum(a), tuple(-np.array(a)))))

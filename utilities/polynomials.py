"""Python equivalents of nD_polynomial_array.m, my_legendre_1d.m, piset.m.

Convention: each 1-D Legendre polynomial is orthonormal with respect to the
probability density 1/2 on [-1, 1], NOT Lebesgue measure. Therefore
phi_k(x) = sqrt(2*k+1) * P_k(x), and phi_0(x) = 1.
"""
import math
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

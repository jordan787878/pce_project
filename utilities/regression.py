"""Lecture 7 non-intrusive PCE regression and optional sparse recovery.

Slides 64-66: Psi c ~= u, c_hat = argmin ||Psi c-u||_2. The normal
equations (Psi.T @ Psi)c = Psi.T @ u describe the stationary point for
full-rank overdetermined least squares, but we use QR for stability.
"""
import numpy as np
from scipy.linalg import lstsq
from scipy.sparse.linalg import LinearOperator


class _RealMatrixOperator(LinearOperator):
    """Real matrix operator compatible with SPGL1 0.0.3 and NumPy 2.

    SPGL1 calls np.isreal(A).all() on a LinearOperator. NumPy can return
    a Python bool for an abstract operator, which has no .all() method.
    The scalar array representation supplies the real dtype for that check;
    matrix-vector products still use the complete original matrix.
    """

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)
        super().__init__(dtype=self.matrix.dtype, shape=self.matrix.shape)

    def _matvec(self, vector):
        return self.matrix @ vector

    def _rmatvec(self, vector):
        return self.matrix.T @ vector

    def __array__(self, dtype=None, copy=None):
        return np.array(0.0, dtype=dtype or self.dtype)


def least_squares_fit(psi: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute an unregularized LS solution with pivoted QR (gelsy).

    For N < M, scipy.linalg.lstsq returns the minimum-L2-norm solution among
    infinitely many exact interpolants. This does NOT uniquely identify the
    true PC coefficients. Avoid the numerically unstable normal equations.
    """
    coeffs, _, rank, _ = lstsq(
        np.asarray(psi, dtype=np.float64),
        np.asarray(u, dtype=np.float64).reshape(-1),
        cond=None, lapack_driver='gelsy', check_finite=False
    )
    return coeffs, int(rank)


def pce_moments(coeffs: np.ndarray) -> tuple[float, float]:
    """Moments for an orthonormal basis with the constant term at index 0."""
    c = np.asarray(coeffs).reshape(-1)
    return float(c[0]), float(np.dot(c[1:], c[1:]))


def compressed_sensing_fit(
    psi: np.ndarray, u: np.ndarray, relative_sigma: float = 0.005,
    max_iterations: int = 100000, verbosity: int = 0, solver: str = 'spgl1'
) -> tuple[np.ndarray, float, dict]:
    """SPGL1 basis-pursuit denoise: min ||c||_1 s.t. ||Psi*c-u||_2 <= delta.

    Requires `pip install spgl1`. The "sigma" used by spg_bpdn is the
    *absolute* residual tolerance delta, unlike the homework's relative 0.005.
    """
    if solver == 'lasso':
        return _lasso_bpdn(psi, u, relative_sigma)
    if solver != 'spgl1':
        raise ValueError("solver must be 'spgl1' or 'lasso'")
    try:
        from spgl1 import spg_bpdn
    except ImportError as exc:
        raise ImportError(
            'Part 2 requires SPGL1: run `pip install spgl1`. '
            'Part 1 runs without this optional package.'
        ) from exc
    u = np.asarray(u, dtype=float).reshape(-1)
    response_scale = float(np.linalg.norm(u))
    delta = relative_sigma * response_scale
    if response_scale == 0:
        return np.zeros(np.shape(psi)[1]), 0.0, dict(delta=0.0, residual_norm=0.0)
    # BPDN is homogeneous: scale the response and tolerance together, then
    # restore coefficient units. Large raw counts otherwise impair line search.
    coeffs, residual, gradient, info = spg_bpdn(
        _RealMatrixOperator(psi), u / response_scale, relative_sigma,
        iter_lim=max_iterations, verbosity=verbosity,
        opt_tol=1e-6, bp_tol=1e-6, step_max=1.0
    )
    coeffs = coeffs * response_scale
    residual = residual * response_scale
    info = dict(info)
    info['response_scale'] = response_scale
    info['delta'] = float(delta)
    info['residual_norm'] = float(np.linalg.norm(residual))
    if info['residual_norm'] > delta * 1.001 + 1e-10 * response_scale:
        raise RuntimeError(
            f'SPGL1 did not meet the residual tolerance: '
            f'{info["residual_norm"]:.6g} > {delta:.6g}; '
            f'status={info.get("stat")}, iterations={info.get("niters")}'
        )
    return coeffs, float(delta), info


def _lasso_bpdn(psi: np.ndarray, u: np.ndarray, relative_sigma: float):
    """Optional numerical cross-check using the Lasso/BPDN convex dual.

    This is NOT SPGL1; tune the Lasso penalty until its residual is at most
    the required BPDN threshold. Appropriate for making this example runnable
    when optional spgl1 is unavailable. Uses warm-started coordinate descent.
    """
    from sklearn.linear_model import Lasso
    a = np.asarray(psi, dtype=np.float64)
    b = np.asarray(u, dtype=np.float64).ravel()
    bn = float(np.linalg.norm(b))
    target = float(relative_sigma)
    b_scaled = b / bn
    alpha0 = float(np.max(np.abs(a.T @ b_scaled)) / len(b))
    # model = Lasso(fit_intercept=False, max_iter=40000, tol=2e-9,
    #               warm_start=True, selection='cyclic')
    model = Lasso(
        fit_intercept=False,
        max_iter=200000,
        tol=1e-7,
        warm_start=True,
        selection='random',
        random_state=0,
    )

    def at(alpha):
        model.set_params(alpha=alpha)
        model.fit(a, b_scaled)
        return float(np.linalg.norm(a @ model.coef_ - b_scaled))

    # Find a feasible point using a decreasing regularization path (avoids
    # expensive near-interpolating fits at an unnecessarily tiny alpha).
    hi = alpha0
    lo = alpha0 * 1e-3
    res = at(lo)
    for _ in range(10):
        if res <= target:
            break
        hi = lo
        lo /= 5.0
        res = at(lo)
    else:
        raise RuntimeError('Lasso solver did not find a feasible BPDN point.')

    # Geometric bisection: residual is monotone in alpha at optimum.
    for _ in range(16):
        mid = np.sqrt(lo*hi)
        res_mid = at(mid)
        if res_mid <= target:
            lo = mid
        else:
            hi = mid
    residual_scaled = at(lo)  # Refit exactly at the last feasible point.
    c = model.coef_ * bn
    residual_norm = float(residual_scaled * bn)
    delta = float(target * bn)
    return c, delta, dict(
        delta=delta, residual_norm=residual_norm,
        alpha=float(lo), solver='sklearn Lasso (BPDN dual; not SPGL1)',
        iterations=int(model.n_iter_)
    )

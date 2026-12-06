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
    if bn == 0:
        return np.zeros(a.shape[1]), 0.0, dict(delta=0.0, residual_norm=0.0, iterations=0)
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


def algorithm1_fit(psi, u, solver, seed):
    """Select an absolute BPDN bound using Algorithm 1 of refs/sensitivity_analysis.pdf."""
    n = len(u)
    if n < 2:
        raise ValueError('Algorithm 1 needs at least two samples')
    nv = max(1, round(0.1 * n))
    order = np.random.default_rng(seed).permutation(n)
    valid, recon = order[:nv], order[nv:]
    ar, br = psi[recon], u[recon]
    av, bv = psi[valid], u[valid]
    norm_r = np.linalg.norm(br)
    norm_full = np.linalg.norm(u)

    def solve(a, b, bound, scale):
        if bound >= scale:
            return np.zeros(a.shape[1])
        coeff, _, info = compressed_sensing_fit(a, b, solver=solver, relative_sigma=bound / scale)
        residual = np.linalg.norm(a @ coeff - b)
        if not np.isfinite(residual) or residual > bound * 1.001 + 1e-10 * scale:
            raise RuntimeError(f'residual {residual:g} exceeds bound {bound:g}')
        if solver == 'spgl1' and info.get('stat') not in (1, 2):
            raise RuntimeError(f'SPGL1 stopped with status {info.get("stat")}')
        return coeff

    # The paper leaves the grid to the practitioner. Include the legacy 0.5%
    # target, as well as the zero-coefficient solution at the upper endpoint.
    fractions = np.unique(np.append(np.geomspace(1e-4, 1.0, 17), 0.005))
    least_squares, _ = least_squares_fit(ar, br)
    floor = np.linalg.norm(ar @ least_squares - br)
    scores = []
    for gamma_r in np.unique(fractions * norm_r):
        if gamma_r + 1e-10 * norm_r < floor:
            continue
        try:
            coeff = solve(ar, br, gamma_r, norm_r)
        except RuntimeError as error:
            print(f'Algorithm 1 N={n}: skipping gamma_r={gamma_r:g} ({error})', flush=True)
            continue
        scores.append((np.linalg.norm(av @ coeff - bv), gamma_r))
    if not scores:
        raise RuntimeError(f'Algorithm 1 N={n}: no reconstruction candidate succeeded')
    gamma_v, gamma_r = min(scores)
    gamma = np.sqrt(n / len(recon)) * gamma_r
    try:
        coeff = solve(psi, u, gamma, norm_full)
    except RuntimeError as error:
        raise RuntimeError(f'Algorithm 1 N={n}: final fit at selected gamma={gamma:g} failed: {error}') from error
    return coeff, gamma, dict(alg1=True, n_reconstruction=len(recon), n_validation=nv,
                              gamma_r=gamma_r, gamma_v=gamma_v, cv_seed=seed)

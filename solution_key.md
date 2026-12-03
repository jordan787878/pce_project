# ASEN 6412 — Homework 5, Problem 1

**Instructor solution key: Legendre polynomial chaos for a heat-driven cavity-flow QoI**

The quantity of interest is the vertical velocity evaluated at `(0.25, 0.25)`. The governing PDE does **not** need to be solved: the problem supplies paired realizations of the 20 independent, uniform `[-1, 1]` input variables and the resulting QoI. We fit a third-order total-degree Legendre polynomial chaos expansion (PCE) to these pairs.

## Data note

Although the homework handout says `N = 2500`, the uploaded MATLAB files contain **30,000 paired samples**: `y_samples` has shape `(30000,20)` and `u_samples` has shape `(30000,1)`. Hence the largest requested `4(P+1) = 7084` least-squares experiment is feasible **with these supplied files**. To avoid quietly changing the experiment, we always select exactly the requested number of rows (rounded upward); the 30,000-row output set is used only for an empirical Monte Carlo (MC) benchmark.

The empirical moments using all 30,000 `u` values are:

- **Mean:** `9.215482688656204e-4`
- **Population-form sample variance:** `5.005898205e-7` (`ddof=0`)

These empirical values are a useful benchmark, **not exact analytical moments** of the stochastic PDE solution.

## Basis construction and exact moment formulas

Let `d = 20` and total degree `p = 3`. The set of multi-indices is

\[
\mathcal A_p=\{\boldsymbol\alpha\in\mathbb N_0^{20}:|\boldsymbol\alpha|_1\le3\}.
\]

The number of PCE terms, including the constant, is

\[
M=P+1=\binom{d+p}{p}=\binom{23}{3}=\boxed{1771}.
\]

For independent variables `y_k ~ Uniform[-1,1]`, normalized univariate Legendre polynomials are

\[
\varphi_n(y_k)=\sqrt{2n+1}\,P_n(y_k),\qquad \mathbb E[\varphi_n(Y_k)\varphi_m(Y_k)]=\delta_{nm}.
\]

Consequently the multivariate basis `Psi_alpha(y) = product_{k=1}^{20} phi_{alpha_k}(y_k)` is orthonormal with respect to the joint input distribution. Using an index order where `alpha=(0,...,0)` comes first:

\[
u(\mathbf y)\approx\sum_{j=0}^{M-1}c_j\Psi_j(\mathbf y),\quad
\boxed{\mathbb E[u]\approx c_0},\quad
\boxed{\operatorname{Var}(u)\approx\sum_{j=1}^{M-1}c_j^2}.
\]

**Common grading pitfall:** `sqrt(2n+1)` normalization is essential; without it, `sum(c_j**2)` is not the correct PCE variance. Also, the constant coefficient is the mean, **not** the variance contribution.

## Part 1 — Unregularized least-squares regression

For paired observations `(y_i, u_i)`, form the `N x M` measurement matrix

\[
\mathbf \Psi_{ij}=\Psi_j(\mathbf y_i),\qquad
\hat{\mathbf c}_{LS}\in\arg\min_{\mathbf c\in\mathbb R^M}
\|\mathbf \Psi\mathbf c-\mathbf u\|_2^2.
\]

We use a rank-revealing least-squares routine that returns the **minimum Euclidean norm** solution if `N < M`. When `N < 1771`, the problem is underdetermined and its PCE coefficients are not uniquely determined by the samples. When `N > 1771`, the system is overdetermined (assuming full column rank).

Because fractional `N` is impossible, we apply `ceil()` to the requested ratios: `N = 886, 1594, 1949, 7084`.

| `N` | `N/M` | PCE mean | PCE variance | Variance error vs. 30k MC |
|---:|---:|---:|---:|---:|
| 886 | 0.5003 | 0.000502251 | 4.642886e-7 | -7.25% |
| 1594 | 0.9001 | 0.000841677 | 5.183317e-7 | +3.54% |
| 1949 | 1.1005 | 0.000920836 | 5.033023e-7 | +0.54% |
| 7084 | 4.0000 | 0.000920610 | 5.016252e-7 | +0.21% |

**Interpretation:** The mean is appreciably biased for the underdetermined `N=886` and `N=1594` minimum-norm least-squares solutions. The variance at `N=1594` overshoots the 30,000-sample reference by about `3.54%`. A reasonably converged variance is obtained around **`N ≈ 1.1 M = 1949`** for this particular dataset, with a relative difference below `1%` from the empirical reference. The larger `N = 7084` improves the estimate slightly. Do not claim that `N≈1.1M` is a universal sufficient sample size for third-order PCE.

![LS mean and variance for first rows and random sample choices](results/ls_convergence.png)

### First rows versus randomly selected rows

The homework also asks what happens if we choose the input/output pairs **at random, without replacement**, rather than using the first `N` rows. We repeat the selection **10 times**, with seeds 2026 through 2035. For each sample size `N`, we fit 10 separate least-squares PCEs and compute a PCE mean and a PCE variance for each fit.

In Figure 1, the **orange squares** show the average of the 10 PCE estimates. The **light orange band** shows their **minimum-to-maximum range** at each `N`. Individual trials are omitted from the figure but are retained in `results/moments.csv`; the plotted pointwise averages and band limits are saved in `results/random_envelope.csv`. The band is an observed range across these trials, **not a confidence interval**.

| `N` | Average of 10 PCE means | Range of 10 PCE means | Average of 10 PCE variances | Range of 10 PCE variances |
|---:|---:|---:|---:|---:|
| 886 | 0.000484723569 | [0.000468481033, 0.000500520628] | 4.67104922e-07 | [4.54442555e-07, 4.77153084e-07] |
| 1594 | 0.000826410094 | [0.000818817373, 0.000840781745] | 5.24128379e-07 | [5.12073213e-07, 5.34221708e-07] |
| 1949 | 0.000920306699 | [0.00091947565, 0.000921377972] | 5.02554348e-07 | [5.00490238e-07, 5.04263329e-07] |
| 7084 | 0.000920617107 | [0.000920442314, 0.000920816] | 5.0170511e-07 | [5.01210341e-07, 5.02064241e-07] |

**Interpretation:** With `N < 1771`, the least-squares problem has fewer observations than coefficients, and the estimates depend noticeably on which data pairs are chosen. At `N = 1949` and `7084`, the orange bands become narrow and the random-sampling averages closely match the first-`N` estimates. This illustrates reduced sensitivity to the selected sample rows as `N` increases. Random selection does not make an underdetermined unregularized fit uniquely identifiable.

## Part 2 — Compressive sampling (basis pursuit denoise)

Now use `N = ceil([0.2, 0.5, 0.9] M) = [355, 886, 1594]` and solve

\[
\hat{\mathbf c}_{CS}\in \arg\min_{\mathbf c}\|\mathbf c\|_1
\quad\text{such that}\quad
\|\mathbf\Psi\mathbf c-\mathbf u\|_2\le\delta,
\quad\delta=0.005\,\|\mathbf u\|_2.
\]

The assignment specifies `SPGL1` for this basis-pursuit-denoise problem. In Python, the matching call is

```python
from spgl1 import spg_bpdn
delta = 0.005 * np.linalg.norm(u[:N])
c, residual, gradient, info = spg_bpdn(
    Psi[:N], u[:N], delta,
    iter_lim=6000, verbosity=0, opt_tol=1e-9, bp_tol=1e-9
)
mean, variance = c[0], np.dot(c[1:], c[1:])
```

**Numerical verification available in this package:** The `spgl1` module could not be installed in this execution environment. Therefore the following figures and numbers were generated by a separate, optional solver using scikit-learn's Lasso with its regularization parameter calibrated to satisfy the **same BPDN residual constraint**. This computes the convex dual-equivalent formulation to numerical tolerances, **but these specific results must not be labeled SPGL1 output**. The package includes the explicit SPGL1 path for repeating the assignment exactly when available.

To compare the methods fairly, solve ordinary minimum-norm least squares
**using the same first `N` sample pairs** at all three BPDN sample sizes.
Every case below has `N < M = 1771`, so the LS solution is underdetermined;
the minimum-norm coefficients are not uniquely identified by the data.

| `N` | `N/M` | Method | PCE mean | PCE variance | Variance error vs. 30k MC |
|---:|---:|---|---:|---:|---:|
| 355 | 0.2005 | Least squares | 0.000222598 | 2.722793e-7 | -45.61% |
| 355 | 0.2005 | CS (BPDN cross-check) | 0.000918151 | 4.979392e-7 | -0.53% |
| 886 | 0.5003 | Least squares | 0.000502251 | 4.642886e-7 | -7.25% |
| 886 | 0.5003 | CS (BPDN cross-check) | 0.000920228 | 5.001825e-7 | -0.08% |
| 1594 | 0.9001 | Least squares | 0.000841677 | 5.183317e-7 | +3.54% |
| 1594 | 0.9001 | CS (BPDN cross-check) | 0.000920497 | 5.014285e-7 | +0.17% |

The **same row order and sample values** are used for both methods in every
pair of rows. The supplied CSV `results/part2_comparison.csv` includes these
side-by-side statistics and relative errors. The BPDN numbers above were
computed with the Lasso-dual cross-check rather than the SPGL1 package.

The residual thresholds were satisfied approximately (reported achieved residuals, respectively, `1.09e-4`, `1.72e-4`, `2.35e-4`). The target threshold itself is sample-dependent through `||u[:N]||_2`.

![Sparse PCE convergence](results/cs_convergence.png)

## Part 3 — Relative performance and interpretation

![Least squares versus compressive PCE](results/ls_vs_cs.png)

**Compressive sampling is considerably more data-efficient for this dataset.** With the identical first `N=355` observations, the minimum-norm least-squares variance has a relative error of **-45.61%**, compared with **-0.53%** for BPDN. At `N=886`, least squares has **-7.25%** error versus **-0.08%** for BPDN. At `N=1594`, least squares has **+3.54%** error versus **+0.17%** for BPDN. The sparse fits also yield substantially better PCE mean estimates at all three sample sizes. Ordinary least squares becomes more reliable in this example near or above `M`, especially around `N=1949` and beyond.

The plausible explanation is **compressibility**: although the full total-degree basis contains 1771 candidate functions, the QoI seems well represented by relatively few significant coefficients. An `L1` solver promotes this sparsity; unregularized minimum-norm least squares instead spreads the fit across the many eligible coefficients when the regression is underdetermined. This interpretation is supported by the observed sample efficiency but is not a formal proof of coefficient sparsity or a general performance guarantee.

For grading, look for: (1) the correct orthonormal Legendre basis and dimension count, (2) the mean/variance coefficient identities, (3) correct use of minimum-norm LS and explicit handling of underdetermined systems, (4) random-without-replacement comparisons on nested or independently selected subsets, (5) the BPDN residual tolerance `delta = 0.005 ||u||`, and (6) comparative interpretation acknowledging that the MC reference is empirical rather than exact.

## Reproducibility

Run from the project root. For the required SPGL1 algorithm: `python main.py --method both --random-reps 10 --cs-solver spgl1` after installing the optional package. To reproduce the numerical evidence included here: `python main.py --method both --random-reps 10 --cs-solver lasso`, with `scikit-learn` installed. Executable tests are in `tests/test_pce.py`, and the raw numerical outputs are in `results/moments.csv`; the direct Part 2 LS-versus-BPDN comparison is in `results/part2_comparison.csv`.

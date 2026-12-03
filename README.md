# ASEN 6412, Homework 5, Problem 1 — Python instructor solution

This package follows Lecture 7 (especially slides 63-66) for **non-intrusive least-squares PCE**. It contains **the actual uploaded input/output data**, Python translations of the provided MATLAB polynomial utilities, a reusable regression utility, a single main script, tests, numerical output, convergence plots, and an instructor solution key. It covers **all three parts of Problem 1**. Solving the underlying heat-flow PDE is not required because the homework supplies its input/output samples.

## Directory structure

```text
problem1_solution/
├── data/
│   ├── y_samples.mat            # (30,000, 20)
│   └── u_samples.mat            # (30,000, 1)
├── utilities/
│   ├── __init__.py
│   ├── data_loader.py           # MATLAB input/output loader and checks
│   ├── polynomials.py          # nD_polynomial_array, my_legendre_1d, piset
│   └── regression.py           # LS, PCE moments, SPGL1, optional Lasso cross-check
├── main.py                     # run experiments and generate figures/tables
├── requirements.txt
├── requirements-optional.txt
├── tests/test_pce.py
├── results/                    # generated plots and numerical CSVs
├── latex/                     # Editable LaTeX source of the solution key
│   ├── main.tex
│   ├── sections/01_least_squares.tex
│   ├── sections/02_compressive_sampling.tex
│   └── sections/03_reproducibility.tex
├── references/                # Original supplied MATLAB functions
├── solution_key.md             # derivation and instructor commentary
└── solution_key.pdf            # printable version of the solution key
```

## Set up and run

From this folder, in a Python 3.10+ environment:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

To fit and save the first-N least-squares models, run (random trials default to zero):

```bash
python main.py --method ls
```

The LS sample counts are read from `configs/pce_ls_fitted_sample_size.json`
relative to the project directory:

```json
{
  "sample_sizes": [886, 1594, 1949, 7084]
}
```

To enable random trials, add `--random-reps 10`.

Edit this list to choose your N values. Counts must be distinct positive integers
no larger than the available paired data count; they are fitted in ascending
order. Random LS trials, when enabled, use the same counts. To use another file:

```bash
python main.py --method ls --ls-config my_sample_sizes.json
```

With the default config, the command saves `results/models/pce_ls_first_N886.npz`,
`pce_ls_first_N1594.npz`, `pce_ls_first_N1949.npz`, and
`pce_ls_first_N7084.npz`. Each archive contains the fitted `coefficients`,
polynomial `indices`, basis convention, sample count, method, selection, and
solver diagnostics. Running again overwrites models with the same filenames.
First-N CS fits and their paired LS baselines are also saved when requested.
CS sample counts retain the assignment's N/M ratios of 0.2, 0.5, and 0.9;
`--method both` or `--method cs` also fits any LS baselines needed at those
counts. Existing model files for other N values remain in `results/models/`;
the evaluation script loads all matching model files there.

Reload a model and predict at input rows `y_new` (shape `(n, 20)`, using the same
input coordinates on `[-1, 1]` as the training data):

```python
import numpy as np
from utilities import design_matrix

with np.load('results/models/pce_ls_first_N7084.npz', allow_pickle=False) as model:
    predictions = design_matrix(y_new, model['indices']) @ model['coefficients']
```

## Evaluate and visualize saved models

```bash
python evaluate_models.py
```

This reads `results/models/pce_*_first_N*.npz` without refitting. Outputs in
`results/evaluation/` include mean/variance convergence plots in the original
style, holdout error curves, a prediction/residual plot for each model, and
`evaluation.csv` with moments, RMSE, MAE, relative L2 error, and R².
Moments use the orthonormal coefficients (`mean = c[0]`,
`variance = sum(c[1:]**2)`) and are compared to all provided outputs as the
empirical MC reference. Prediction metrics use a common holdout consisting of
all paired rows after the largest training N among loaded models. Keep the
original training data order; for example, with maximum N=7084 and 30000 rows,
the holdout is rows 7085–30000. The full-data MC reference includes training
rows and is distinct from this holdout check. Random-trial bands cannot be
recreated from these first-N model files alone.

When `--method cs` or `--method both` is selected, the program also fits
first-N least squares at all three BPDN sample sizes and generates
`results/part2_comparison.csv` and `results/ls_vs_cs.png`. The Part 1
10-selection band is unchanged.

## Sensitivity analysis of saved PCE models

Compute global first-order and total-order Sobol' indices for every `.npz`
model in `results/models/`, without loading training data or refitting:

```bash
python sensitivity_analysis.py
```

For one model, including sensitivity along slices with the first input fixed:

```bash
python sensitivity_analysis.py --model results/models/pce_ls_first_N7084.npz --slice-dim 1
```

To analyze all saved models along slices of another input:

```bash
python sensitivity_analysis.py --slice-dim 5 --slice-points 101
```

`--slice-dim` uses **1-based input numbers**: 1 means `y1`, 20 means `y20`
for the current 20-dimensional models. Slice values cover the standardized
coordinate interval `[-1, 1]`, using 101 exact PCE evaluations by default
for smooth slice curves. Increase `--slice-points` for a denser grid.
The dimension is inferred from each model.
Optional arguments include `--models-dir`, `--output-dir`, and `--top 8`
(the number of curves shown in the slice plot). `--model` accepts multiple paths.

Each model gets its own directory under `results/sensitivity/<model_name>/`:

- `global_sobol.png` and `global_sobol.csv`: first-order and total-order indices.
- `sliced_yJ.png`: total indices versus fixed `yJ`, plus a heatmap of all remaining inputs.
- `sliced_yJ.csv`: first-order and total-order indices, mean, and variance at each slice.

The reusable calculations live in `utilities/sensitivity.py`. For an
orthonormal expansion with independent uniform inputs, global variance is
`sum(c[nonconstant]**2)`. A first-order numerator includes terms involving
only that input; a total-order numerator includes every term involving it,
including interactions. Total-order indices can sum to more than one.
For slices, terms with the same remaining multi-index are combined as
`sum_b c[alpha,b] * L_b(fixed_value)` **before squaring**. The fixed input is
excluded from the slice indices; the remaining inputs retain their original
independent uniform distributions. Zero-variance models or slices have
undefined indices (`NaN` in CSV, gaps in plots).

Results describe the saved surrogate and depend on its accuracy. They do not
require new simulator evaluations. Input labels use polynomial column order
(`y1`, `y2`, etc.); no physical parameter names or bounds are inferred.


### Reading the slice sensitivity plots

In `sliced_yJ.png`, input `yJ` is fixed at values across `[-1, 1]` in
standardized coordinates. The left panel shows total Sobol' index curves for
the top-ranked remaining inputs. The right panel is a heatmap of **all remaining
inputs**: the horizontal axis is the fixed `yJ` value, the vertical axis lists
inputs, and color indicates their total Sobol' index (yellow: greater influence;
dark purple: little influence). Read vertically to compare inputs at one slice,
or horizontally to see how an input's importance changes with `yJ`.
Each index includes interactions and is normalized by the variance on that
slice. The fixed input is excluded; zero-variance slices have undefined indices.


**Transparency:** The shipped `results/` and the compressed-sensing numbers in the accompanying solution key were produced with the **Lasso-dual cross-check**, since SPGL1 could not be installed in this execution environment. This is *not* a claim that those specific results were computed by SPGL1. For an assignment-faithful run, use `--cs-solver spgl1` and check the residual and convergence diagnostics. Results should be close, but numerical tolerances and algorithms can produce differences.

## Notes

- The document states that there are 2,500 samples; the **provided files contain 30,000 paired observations**. `main.py` detects the actual count and uses first 7,084 rows for the largest requested least-squares run; it uses all 30,000 outputs only as an empirical *Monte Carlo reference*, not an exact known moment.
- The basis has `M = comb(23, 3) = 1771` terms. Sample counts are always integer-rounded upward: Part 1 LS = `[886, 1594, 1949, 7084]`, and Part 2 LS and BPDN both use `[355, 886, 1594]`.
- `numpy/scipy` least squares uses LAPACK's rank-revealing pivoted QR (`gelsy`), including minimum-norm recovery for underdetermined problems. Do not substitute `np.linalg.inv(Psi.T @ Psi) @ Psi.T @ u`: the normal equations fail or become unstable when `N < M`.
- All Legendre polynomials are **orthonormal under uniform(-1,1)**. In particular, `phi_0 = 1`, so mean = `c[0]` and variance = `sum(c[1:]**2)`.
- Random selection is **without replacement from the full 30,000 paired rows**. Each of ten replicates uses nested prefixes of one 7,084-point random selection, with seeds 2026 through 2035. The least-squares plot displays **only the average across the ten random trials (orange squares), with a shaded pointwise minimum-to-maximum range band**, not the individual trial curves. The band is not a confidence interval. All trials remain available in `results/moments.csv`.
- **Part 2 directly compares minimum-norm LS and BPDN at the same first-N input/output pairs for N = 355, 886, 1594.** The corresponding 6-row Table 2 in the LaTeX/PDF reports the PCE mean, variance, and relative variance error for both methods. `results/part2_comparison.csv` contains the paired estimates and errors.
- `results/moments.csv` gives all individual numerical estimates; `results/random_envelope.csv` gives the 10-trial average and pointwise minimum/maximum for both PCE mean and variance; `results/multi_indices.csv` is the 1771-by-20 index array; `results/mc_reference.csv` contains the 30,000-point empirical reference.


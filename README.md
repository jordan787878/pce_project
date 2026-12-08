# Directory structure

```text
problem1_solution/
├── data/new/
│   ├── y_samples.csv            # (1000, 17)
│   └── u_samples.csv            # (1000, 1)
├── utilities/
│   ├── __init__.py
│   ├── data_loader.py          # MATLAB input/output loader and checks
│   ├── polynomials.py          # nD_polynomial_array, my_legendre_1d, piset
│   └── regression.py           # LS, PCE moments, SPGL1, optional Lasso cross-check
├── main.py                     # run experiments and generate figures/tables
├── requirements.txt
├── requirements-optional.txt
├── results/                    # generated plots and numerical CSVs
├── references/                # Original supplied MATLAB functions
```

# Set up and run

From this folder, in a Python 3.10+ environment:

```bash
python -m pip install -r requirements.txt
```

# Pipeline

## Run the training pipeline

```bash
bash run_pipeline.sh
```

The script uses `.venv/bin/python`, changes to the project directory, and runs
these steps: LS fitting and moment evaluation, degree-3 LS fitting
(`configs/pce_deg3_ls_fitted_sample_size.json`, up to N=912) and moment
evaluation, and LS sensitivity slices 15 and 17.
It then fits and evaluates the log10 LS, log10 CS (SPGL1), and log10 CS
Algorithm 1 (SPGL1) models that `run_prediction_validation.sh` needs, plus the
degree-3 log10 CS Algorithm 1 model (`configs/pce_deg3_cs_fitted_sample_size.json`,
output `results/models_cs_deg3_log_alg1`, evaluated in
`results/evaluation_cs_deg3_log_alg1`). Because
of this, SPGL1 is required: run `pip install -r requirements-optional.txt`.
Its last step runs `plot_validation_comparison.py`, which overlays the held-out
validation errors from the `evaluation.csv` files of two model families:
`results/comparison/ls_vs_ls_log_validation.png` (LS vs LS-log) and
`results/comparison/cs_log_vs_cs_log_alg1_validation.png` (CS-log fixed vs
adaptive residual). It stops with an error if the overlaid curves were
validated on different held-out rows.
At the end, it warns if any model listed in `run_prediction_validation.sh` was
not built, for example after a sample-size config change.
It selects the largest LS sample count in the config for sensitivity
(currently N=684). To use another Python environment, set
`PCE_PYTHON=/path/to/python` before the command.

Before cleaning anything, it checks for nonempty `data/new/y_samples.csv`
and `data/new/u_samples.csv`, validates paired samples and configured sample
counts, and checks dependencies. Missing or invalid prerequisites produce a warning and abort
without cleaning existing results. The evaluation config must use the same
data folder as fitting.

After those checks pass, the script **deletes only these folders**, which it
then rebuilds:

* `results/models_ls`, `results/models_deg3_ls`, `results/models_ls_log`, `results/models_cs_log`, `results/models_cs_log_alg1`, `results/models_cs_deg3_log_alg1`
* `results/evaluation_ls`, `results/evaluation_deg3_ls`, `results/evaluation_ls_log`, `results/evaluation_cs_log`, `results/evaluation_cs_log_alg1`, `results/evaluation_cs_deg3_log_alg1`
* `results/sensitivity/pce_ls_first_N<largest_LS_N>`, `results/sensitivity_ls_log`, `results/sensitivity_cs_log_alg1`

It also reruns sensitivity slices 15 and 17 for the log10 LS model (largest LS
N) and the log10 CS Algorithm 1 model (largest CS N). Every other result
folder is kept, including `results/models_cs`, `results/evaluation_cs`,
`results/predictions/`, the GP results, and `results/sensitivity/pce_deg3_ls_first_N912`. The pipeline no longer
fits the raw-count CS (Lasso) models or makes predictions; see the manual
commands below, or run `run_prediction_validation.sh` for predictions. Source data and unrelated results are preserved. Symlinked cleanup
destinations are rejected. Any failing command stops the remaining steps.

## Run the validation pipeline
```bash
bash run_prediction_validation.sh
```

This script runs prediction and validation for every body that has a
`data/project/meshes/real/<body>_params_fit.json` file (currently `arrokoth`,
`bennu`, `itokawa` and `vesta`). Each body also needs a nonempty truth file,
`data/project/occultations/<body>_true_rates.csv`. If either file is missing,
the script stops.

For each body, it runs `predict_models.py` with each trained model listed in
the `models` array in the script:

| Label | Model |
|---|---|
| `lsN684` | `results/models_ls/models/pce_ls_first_N684.npz` |
| `ls_logN684` | `results/models_ls_log/models/pce_ls_first_N684.npz` |
| `cs_logalg1N171` | `results/models_cs_log_alg1/models/pce_cs_first_N171.npz` |
| `cs_logN171` | `results/models_cs_log/models/pce_cs_first_N171.npz` |

Predictions are saved to `results/predictions/<body>_<label>.csv`. Next,
`validate_models.py` plots all the predictions against the truth and saves the
figure to `results/validation/<body>_<label1>_<label2>_..._vs_truth.png`, for
example
`results/validation/arrokoth_lsN684_ls_logN684_cs_logalg1N171_cs_logN171_vs_truth.png`.
If the sweep varies more than one parameter, it saves one figure per setting of
the other parameters and adds that setting to the file name. To compare a
different set of models, edit the `models` array. Line styles are set by method, for any sample size N, with
shell-style patterns passed to `validate_models.py`: the `highlight` array
(`ls_logN[0-9]*`, `cs_logalg1N[0-9]*`) is drawn as thick dashed lines
(`--highlight`), the `dotted` array (`lsN[0-9]*`, `cs_logN[0-9]*`) as thin
dotted lines (`--dotted`), and any other model as a regular dashed line.

For each body it also makes a second plot with the same models plus the
degree-3 log10 CS Algorithm 1 model with the largest N in
`results/models_cs_deg3_log_alg1/models` (label `cs_deg3_logalg1N<N>`, currently
N=912), saved in a separate folder,
`results/validations_extend/<body>_lsN684_ls_logN684_cs_logalg1N171_cs_logN171_cs_deg3_logalg1N912_vs_truth.png`,
so `results/validation/` keeps only the original plots.
The script stops if that folder has no models. Without `--highlight`, all predictions are
dashed. Like the main pipeline, it
uses `.venv/bin/python` unless you set `PCE_PYTHON=/path/to/python`.

For Arrokoth only, it also predicts with the degree-3 LS model
(`deg3_lsN912`, `results/models_deg3_ls/models/pce_ls_first_N912.npz`) and
plots it with `lsN684` against the truth in
`results/validation/arrokoth_lsN684_deg3_lsN912_vs_truth.png` (see the
optional plot below). To change the body or models for this extra plot, edit
`extra_body` and `extra_models` in the script.

To run one or more specific bodies, pass their names (the `<body>` part of the
file names):
```bash
bash run_prediction_validation.sh arrokoth
bash run_prediction_validation.sh bennu vesta
```

## Key plots
* Convergence of LS PCE Models (deg 2): results/evaluation_ls/ls_convergence.png
* However, it turns out the fitting the raw output is not a good idea, even if degree p and number of samples used for fitting increase: results/validation/arrokoth_lsN684_deg3_lsN912_vs_truth.png
* To enforce non-negative output of the PCE models, we fit PCE to log(u), the convergence of the LS (deg 2) PCE models: results/evaluation_ls_log/ls_convergence.png
* We also do CS (deg 2) PCE models using 
  * fixed residual 5%: results/comparison/lsN684_vs_csN171_cs1.png
  * adaptive residual with cross validation (Alg 1): results/comparison/lsN684_vs_csN171_cs2.png
  
  It turns out that Alg 1 yields to a sparser PCE
* Sensitivity analysis
  * LS-PCE: See results/sensitivity/pce_ls_first_N684
  * Log-LS-PCE: See results/sensitivity_ls_log
* Validation to truth: See results/validation
  
  Overall, with deg 2, the Log-LS-PCE, and the Log-CS-Alg1-PCE do really well.

  Note that thte truth uses more complex shapes and simulation, whereas the PCEs are learned from simple shapes and less complex simulated samples.

## Individual Steps in the pipeline

### Prepare the data
Prepare data in data/new

named it as u_samples.csv and y_samples.csv

where u_samples.csv is the output and y_samples.csv is the input

Bad draws are always skipped. `data/project/meshes/generated/meshes.csv`
marks draws whose mesh failed (`status` other than `ok`; currently draws 63,
71 and 575, which are not watertight). That is why 1003 draws were generated:
the 3 bad ones leave 1000 usable samples. `load_samples` removes these draws
from both CSV files before pairing, so all fitting (`main.py`), evaluation
(`evaluate_models.py`), GP and pipeline steps use the same 1000 samples, and
"first N" means the first N good draws. The mesh log must exist, otherwise
loading stops with an error.

### Build Least Square PCE models
Edit configs/pce_ls_fitted_sample_size.json to set how many samples are used to build the least square PCE models
```bash
python main.py --method ls \
  --data-dir data/new \
  --ls-config configs/pce_ls_fitted_sample_size.json \
  --degree 2 \
  --output-dir results/models_ls
```
### Evaluate Least Square PCE models
```bash
python evaluate_models.py \
  --models-dir results/models_ls/models \
  --data-dir data/new \
  --output-dir results/evaluation_ls
```
Besides the mean/variance plot (`ls_convergence.png`), this computes a
held-out validation error. The held-out set is every row after the largest
training N among the models in `--models-dir`. For example, with N up to 684,
rows 685 onward are held out. For each model, the relative L2 error
‖û − u‖₂/‖u‖₂ and the RMSE (count scale; log10 models are converted back to
counts) are added to `evaluation.csv` and plotted against N/M in
`ls_validation.png`. The same applies to every `evaluate_models.py` run, for
example `cs_validation.png` for CS folders.
### Build Compressive Sensing PCE models
Edit pce_cs_fitted_sample_sizen to set how many samples are used to build the compressive sensing PCE models

Note: the solver did not converge for N=171
```bash
python main.py --method cs \
  --cs-solver lasso \
  --data-dir data/new \
  --cs-config configs/pce_cs_fitted_sample_size.json \
  --degree 2 \
  --output-dir results/models_cs
```
### Evaluate Compressive Sensing PCE models
Note: hence, it does not converge as N increases to 171
```bash
python evaluate_models.py \
  --models-dir results/models_cs/models \
  --output-dir results/evaluation_cs
```
### Build Log10 Least Square PCE models
```bash
python main.py --method ls \    
  --data-dir data/new \                                       
  --ls-config configs/pce_ls_fitted_sample_size.json \
  --degree 2 \
  --log_count \
  --output-dir results/models_ls_log
```
### Evaluate Log10 Least Square PCE models
```bash
python evaluate_models.py \     
  --models-dir results/models_ls_log/models \                 
  --data-dir data/new \                                       
  --output-dir results/evaluation_ls_log
```
### Build Log10 Compressive Sensing PCE models
```bash
python main.py --method cs \
  --cs-solver spgl1 \
  --data-dir data/new \
  --cs-config configs/pce_cs_fitted_sample_size.json \
  --degree 2 --log_count \
  --output-dir results/models_cs_log
```
### Evaluate Log10 Compressive Sensing PCE models
```bash
python evaluate_models.py \
  --models-dir results/models_cs_log/models \
  --data-dir data/new \
  --output-dir results/evaluation_cs_log
```
### Build Log10 Alg1 Compressive Sensing PCE models
NOTE: Alg 1 comes from Algoritm 1 in refs/sensitivity_analysis.pdf

Without Algorithm 1, the CS PCE uses a fixed 0.5% bound on the relative L₂ training residual in log10(count). 

With Algorithm 1, validation errors guide the choice of that bound before the model is refit on all training draws. 

For N=171 fit, Algorithm 1 selected a 1.79% bound and retained 57 nonzero coefficients, compared with 163 under the fixed bound.
```bash
python main.py --method cs \
  --cs-solver spgl1 \
  --data-dir data/new \
  --cs-config configs/pce_cs_fitted_sample_size.json \
  --degree 2 --log_count --alg1 \
  --output-dir results/models_cs_log_alg1
```
### Evaluate Log10 Alg1 Compressive Sensing PCE models
```bash
python evaluate_models.py \
  --models-dir results/models_cs_log_alg1/models \
  --data-dir data/new \
  --output-dir results/evaluation_cs_log_alg1
```
```bash
python main.py --method cs \
  --cs-solver spgl1 \
  --data-dir data/new \
  --cs-config configs/pce_deg3_cs_fitted_sample_size.json \
  --degree 3 --log_count --alg1 \
  --output-dir results/models_cs_deg3_log_alg1
```
```bash
python evaluate_models.py \
  --models-dir results/models_cs_deg3_log_alg1/models \
  --data-dir data/new \
  --output-dir results/evaluation_cs_deg3_log_alg1
```

### Coefficients comparison
Note: this shows that compressive sensing using Alg1 is more sparse
```bash
python plot_pce_coefficients.py \
  --reference results/models_ls_log/models/pce_ls_first_N684.npz \
  --cs results/models_cs_log/models/pce_cs_first_N171.npz \
       results/models_cs_log_alg1/models/pce_cs_first_N171.npz
```

### Sensitivity Analysis
Edit results/models_ls/models/pce_ls_first_N684.npz to set which PCE model to use for sensitivity analysis
```bash
python sensitivity_analysis.py --model results/models_ls/models/pce_ls_first_N684.npz --slice-dim 15
python sensitivity_analysis.py --model results/models_ls/models/pce_ls_first_N684.npz --slice-dim 17
python sensitivity_analysis.py \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --slice-dim 15 \                                            
  --output-dir results/sensitivity_ls_log
python sensitivity_analysis.py \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --slice-dim 17 \                                            
  --output-dir results/sensitivity_ls_log
python sensitivity_analysis.py \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --slice-dim 15 \
  --output-dir results/sensitivity_cs_log_alg1
python sensitivity_analysis.py \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --slice-dim 17 \
  --output-dir results/sensitivity_cs_log_alg1
```
### PCE Prediction
Edit data/project/meshes/real/arrokoth_params_fit.json to set which input parameters to use

Edit results/models_ls/models/pce_ls_first_N684.npz to set which model to use for prediction

#### Arrokoth
```bash
python predict_models.py \
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --model results/models_ls/models/pce_ls_first_N684.npz
python predict_models.py \      
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --output results/predictions/arrokoth_ls_logN684.csv
python predict_models.py \
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --output results/predictions/arrokoth_cs_logalg1N171.csv
python predict_models.py \
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --model results/models_cs_log/models/pce_cs_first_N171.npz \
  --output results/predictions/arrokoth_cs_logN171.csv
```

#### Bennu
```bash
python predict_models.py \
  --input data/project/meshes/real/bennu_params_fit.json \
  --model results/models_ls/models/pce_ls_first_N684.npz
python predict_models.py \
  --input data/project/meshes/real/bennu_params_fit.json \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --output results/predictions/bennu_ls_logN684.csv
python predict_models.py \
  --input data/project/meshes/real/bennu_params_fit.json \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --output results/predictions/bennu_cs_logalg1N171.csv
python predict_models.py \
  --input data/project/meshes/real/bennu_params_fit.json \
  --model results/models_cs_log/models/pce_cs_first_N171.npz \
  --output results/predictions/bennu_cs_logN171.csv
```

#### Itokawa
```bash
python predict_models.py \
  --input data/project/meshes/real/itokawa_params_fit.json \
  --model results/models_ls/models/pce_ls_first_N684.npz
python predict_models.py \
  --input data/project/meshes/real/itokawa_params_fit.json \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --output results/predictions/itokawa_ls_logN684.csv
python predict_models.py \
  --input data/project/meshes/real/itokawa_params_fit.json \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --output results/predictions/itokawa_cs_logalg1N171.csv
python predict_models.py \
  --input data/project/meshes/real/itokawa_params_fit.json \
  --model results/models_cs_log/models/pce_cs_first_N171.npz \
  --output results/predictions/itokawa_cs_logN171.csv
```

#### Vesta
```bash
python predict_models.py \
  --input data/project/meshes/real/vesta_params_fit.json \
  --model results/models_ls/models/pce_ls_first_N684.npz
python predict_models.py \
  --input data/project/meshes/real/vesta_params_fit.json \
  --model results/models_ls_log/models/pce_ls_first_N684.npz \
  --output results/predictions/vesta_ls_logN684.csv
python predict_models.py \
  --input data/project/meshes/real/vesta_params_fit.json \
  --model results/models_cs_log_alg1/models/pce_cs_first_N171.npz \
  --output results/predictions/vesta_cs_logalg1N171.csv
python predict_models.py \
  --input data/project/meshes/real/vesta_params_fit.json \
  --model results/models_cs_log/models/pce_cs_first_N171.npz \
  --output results/predictions/vesta_cs_logN171.csv
```

### Validation against the truth

#### Arrokoth
overall plot
```bash
python validate_models.py \
  --predictions results/predictions/arrokoth_lsN684.csv \
                results/predictions/arrokoth_ls_logN684.csv \
                results/predictions/arrokoth_cs_logalg1N171.csv \
                results/predictions/arrokoth_cs_logN171.csv \
  --truth data/project/occultations/arrokoth_true_rates.csv
```

#### Bennu
overall plot
```bash
python validate_models.py \
  --predictions results/predictions/bennu_lsN684.csv \
                results/predictions/bennu_ls_logN684.csv \
                results/predictions/bennu_cs_logalg1N171.csv \
                results/predictions/bennu_cs_logN171.csv \
  --truth data/project/occultations/bennu_true_rates.csv
```

#### Itokawa
overall plot
```bash
python validate_models.py \
  --predictions results/predictions/itokawa_lsN684.csv \
                results/predictions/itokawa_ls_logN684.csv \
                results/predictions/itokawa_cs_logalg1N171.csv \
                results/predictions/itokawa_cs_logN171.csv \
  --truth data/project/occultations/itokawa_true_rates.csv
```

#### Vesta
overall plot
```bash
python validate_models.py \
  --predictions results/predictions/vesta_lsN684.csv \
                results/predictions/vesta_ls_logN684.csv \
                results/predictions/vesta_cs_logalg1N171.csv \
                results/predictions/vesta_cs_logN171.csv \
  --truth data/project/occultations/vesta_true_rates.csv
```

#### Optional plot
This shows that degree is not a reason why prediction is bad.

The prediction can be negative, which is not physical.

Thus we should enforce output to be non-negative.

```bash
python validate_models.py \
  --predictions results/predictions/arrokoth_lsN684.csv \
                results/predictions/arrokoth_deg3_lsN912.csv \
  --truth data/project/occultations/arrokoth_true_rates.csv
```

# Optional (not necessary for this project)

### Gaussian process prediction
Build GP models
```bash
python gp_model.py fit \
  --data-dir data/new \
  --ls-config configs/pce_ls_fitted_sample_size.json \
  --output-dir results/models_gp/models
```
Evaluate GP models
```bash
python gp_model.py evaluate \
  --models-dir results/models_gp/models \
  --ls-config configs/pce_ls_fitted_sample_size.json \
  --output-dir results/evaluation_gp
```
Make prediction using a GP model
```bash
python gp_model.py predict \
  --model results/models_gp/models/gpN684.joblib \
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --output results/predictions/arrokoth_gpN684.csv
```

### GP fitted to log10(count)

```bash
python gp_model.py fit --data-dir data/new --ls-config configs/pce_ls_fitted_sample_size.json --log_count --output-dir results/models_gp_log/models
python gp_model.py evaluate --models-dir results/models_gp_log/models --ls-config configs/pce_ls_fitted_sample_size.json --output-dir results/evaluation_gp_log
python gp_model.py predict --model results/models_gp_log/models/gpN684.joblib --input data/project/meshes/real/arrokoth_params_fit.json --output results/predictions/arrokoth_gp_logN684.csv
```

The saved model records its target scale. Training requires positive counts.
For comparison with log-count PCE, the GP point prediction is ten raised to
the predicted log10 count (the predictive median). Training errors, evaluation
moments, and prediction CSVs use count units, with variance in counts squared.
The predictive standard deviation includes the fitted observation noise and
uses the lognormal transformation.

### Run PCE prediction and validation together

Run `bash run_prediction_validation.sh` for all cases, or pass exact case names,
for example `bash run_prediction_validation.sh bennu1 bennu2`. Each case pairs
`data/project/meshes/real/<case>_params_fit.json` with
`data/project/occultations/<case>_true_rates.csv`. The script uses the project
virtual environment and the same four saved PCEs for every case. Running it
again replaces that case's matching prediction CSVs and plots.

List-valued parameters form a Cartesian product. Include a column for every
varying physical parameter and a `count` column in the truth CSV. For example,
use `R_a,inc,count` for a radius and inclination sweep, with one row per pair.
Validation uses radius on the horizontal axis when it varies, otherwise the
first varying input in training order. Other varying inputs define separate
plots, with their fixed values in the plot titles and filenames.

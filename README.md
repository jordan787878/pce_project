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

## Run the complete pipeline

```bash
bash run_pipeline.sh
```

The script uses `.venv/bin/python`, changes to the project directory, and runs
all steps below: LS fitting, LS moment evaluation, CS fitting with Lasso,
CS moment evaluation, sensitivity slices 15 and 17, and Arrokoth prediction.
It selects the largest LS sample count in the config for sensitivity and
prediction (currently N=684). To use another Python environment, set
`PCE_PYTHON=/path/to/python` before the command.

Before cleaning anything, it checks for nonempty `data/new/y_samples.csv`
and `data/new/u_samples.csv`, validates paired samples and configured sample
counts, checks dependencies, and validates the prediction JSON against the
training bounds. Missing or invalid prerequisites produce a warning and abort
without cleaning existing results. The evaluation config must use the same
data folder as fitting.

After those checks pass, the script **deletes all directories matching**
`results/models_*` and `results/evaluation_*`, the `results/predictions/` folder, plus
`results/sensitivity/pce_ls_first_N<largest_LS_N>`. This includes outputs from
other configurations under those prefixes. It then rebuilds the pipeline
outputs. Source data and unrelated results are preserved. Symlinked cleanup
destinations are rejected. Any failing command stops the remaining steps.

Pipeline prediction output is explicitly saved to
`results/predictions/arrokoth_lsN684.csv` (with N taken from the config),
matching standalone `predict_models.py`.

## Individual Steps in the pipeline

### Prepare the data
Prepare data in data/new

named it as u_samples.csv and y_samples.csv

where u_samples.csv is the output and y_samples.csv is the input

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
### Sensitivity Analysis
Edit results/models_ls/models/pce_ls_first_N684.npz to set which PCE model to use for sensitivity analysis
```bash
python sensitivity_analysis.py --model results/models_ls/models/pce_ls_first_N684.npz --slice-dim 15
python sensitivity_analysis.py --model results/models_ls/models/pce_ls_first_N684.npz --slice-dim 17
```
### PCE Prediction
Edit data/project/meshes/real/arrokoth_params_fit.json to set which input parameters to use

Edit results/models_ls/models/pce_ls_first_N684.npz to set which model to use for prediction

```bash
python predict_models.py \
  --input data/project/meshes/real/arrokoth_params_fit.json \
  --model results/models_ls/models/pce_ls_first_N684.npz
```

### Validation against the truth
Validate one prediction
```bash
python validate_models.py \
  --predictions results/predictions/arrokoth_lsN684.csv \
  --truth data/project/occultations/arrokoth_true_rates.csv
```
Validate multiple predictions
```bash
python validate_models.py \
  --predictions results/predictions/arrokoth_lsN684.csv \
                results/predictions/arrokoth_gpN684.csv \
                results/predictions/arrokoth_deg3_lsN912.csv \
                results/predictions/arrokoth_deg3_csN912.csv \
  --truth data/project/occultations/arrokoth_true_rates.csv
```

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

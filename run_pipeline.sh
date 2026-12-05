#!/usr/bin/env bash
# Run the README pipeline. All prerequisites are checked before results cleanup.
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$project_dir"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' \
        'Usage: bash run_pipeline.sh' \
        'Uses .venv/bin/python (override with PCE_PYTHON=/path/to/python).' \
        'Checks prepared data and configs before removing results/models_*,' \
        'results/evaluation_*, results/predictions/, and the selected sensitivity folder.' \
        'Then runs LS, CS (Lasso), moment evaluation, sensitivity, and prediction.'
    exit 0
fi
if [[ $# -ne 0 ]]; then
    printf 'WARNING: Unexpected arguments. Use bash run_pipeline.sh --help.\n' >&2
    exit 1
fi

python_bin="${PCE_PYTHON:-$project_dir/.venv/bin/python}"
data_dir='data/new'
ls_config='configs/pce_ls_fitted_sample_size.json'
cs_config='configs/pce_cs_fitted_sample_size.json'
evaluation_config='configs/pce_evaluation.json'
input_file='data/project/meshes/real/arrokoth_params_fit.json'
design_file='data/project/meshes/generated/design.json'
degree=2

warn_abort() {
    printf 'WARNING: %s\nNo results were cleaned; pipeline aborted.\n' "$1" >&2
    exit 1
}

[[ -x "$python_bin" ]] || warn_abort "Python environment not found: $python_bin. Create .venv and install requirements.txt first."
[[ -d "$data_dir" ]] || warn_abort "Prepare the data first: create $data_dir with y_samples.csv and u_samples.csv."

required_files=(
    "$data_dir/y_samples.csv" "$data_dir/u_samples.csv"
    "$ls_config" "$cs_config" "$evaluation_config"
    "$input_file" "$design_file"
    main.py evaluate_models.py sensitivity_analysis.py predict_models.py
)
for path in "${required_files[@]}"; do
    [[ -s "$path" && -r "$path" ]] || warn_abort "Missing, empty, or unreadable prerequisite: $path. See README.md: Prepare the data."
done

printf '[Preflight] Checking dependencies, paired data, sample sizes, and prediction inputs...\n'
# Print only the selected LS sample count to stdout; diagnostics go to stderr.
if ! model_n="$("$python_bin" - "$ls_config" "$cs_config" "$data_dir" \
    "$evaluation_config" "$input_file" "$design_file" "$degree" <<'PY'
import importlib.util
import json
from pathlib import Path
import sys

try:
    for module in ('numpy', 'scipy', 'matplotlib', 'pandas', 'sklearn'):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f'Missing dependency {module}; install requirements.txt in the selected environment')
    from utilities import load_samples, load_input_names
    from main import load_sample_sizes
    from evaluate_models import reference_data_dir
    from predict_models import expand_parameters, standardize_inputs

    ls_config, cs_config, data_dir, eval_config, input_file, design_file, degree = sys.argv[1:]
    y, u = load_samples(data_dir)
    if y.shape[1] < 17:
        raise ValueError('README sensitivity steps require input dimensions 15 and 17')
    ls_ns = load_sample_sizes(ls_config, len(u), 'LS')
    cs_ns = load_sample_sizes(cs_config, len(u), 'CS')
    if reference_data_dir(eval_config) != Path(data_dir).resolve():
        raise ValueError('Evaluation config data_dir must point to data/new, matching the fitting data')
    names = load_input_names(data_dir, y.shape[1])
    with Path(input_file).open() as stream:
        values = expand_parameters(json.load(stream), names)
    standardize_inputs(values, names, design_file)
    print(f'Preflight passed: {len(u)} paired samples, {y.shape[1]} inputs, degree {degree}; '
          f'LS N={ls_ns}; CS N={cs_ns}.', file=sys.stderr)
    print(max(ls_ns))
except Exception as error:
    print(f'WARNING: Preflight failed: {error}', file=sys.stderr)
    sys.exit(1)
PY
)"; then
    warn_abort 'Prepared data, configuration, prediction inputs, or dependencies failed validation.'
fi

model_stem="pce_ls_first_N${model_n}"
ls_model="results/models_ls/models/${model_stem}.npz"
body_name="${input_file##*/}"
body_name="${body_name%.json}"
body_name="${body_name%_params_fit}"
prediction_file="results/predictions/${body_name}_lsN${model_n}.csv"

# Scope deletions to project result folders. Never follow a redirected results root.
[[ ! -L results ]] || warn_abort 'results is a symlink; refusing to clean redirected outputs.'
[[ ! -e results || -d results ]] || warn_abort 'results exists but is not a directory.'
[[ ! -L results/sensitivity ]] || warn_abort 'results/sensitivity is a symlink; refusing to clean redirected outputs.'
shopt -s nullglob
cleanup_targets=()
for path in results/models_* results/evaluation_* results/predictions; do
    [[ ! -L "$path" ]] || warn_abort "Refusing to clean symlink: $path"
    if [[ -d "$path" ]]; then
        cleanup_targets+=("$path")
    fi
done
sensitivity_folder="results/sensitivity/$model_stem"
[[ ! -L "$sensitivity_folder" ]] || warn_abort "Refusing to clean symlink: $sensitivity_folder"
if [[ -d "$sensitivity_folder" ]]; then
    cleanup_targets+=("$sensitivity_folder")
fi

trap 'printf "ERROR: Pipeline stopped at line %s. Check the preceding error; later steps were not run.\n" "$LINENO" >&2' ERR
if [[ ${#cleanup_targets[@]} -gt 0 ]]; then
    printf '[Cleanup] Removing generated output folders:\n'
    printf '  %s\n' "${cleanup_targets[@]}"
    rm -rf -- "${cleanup_targets[@]}"
fi
mkdir -p results

run_step() {
    local label="$1"
    shift
    printf '\n[%s]\n' "$label"
    "$@"
}

run_step '1/7 Fit LS models' "$python_bin" main.py --method ls \
    --data-dir "$data_dir" --ls-config "$ls_config" --degree "$degree" \
    --output-dir results/models_ls

run_step '2/7 Evaluate LS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_ls/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_ls

run_step '3/7 Fit CS models with Lasso' "$python_bin" main.py --method cs \
    --cs-solver lasso --data-dir "$data_dir" --cs-config "$cs_config" \
    --degree "$degree" --output-dir results/models_cs

run_step '4/7 Evaluate CS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_cs/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_cs

run_step '5/7 Sensitivity along y15' "$python_bin" sensitivity_analysis.py \
    --model "$ls_model" --slice-dim 15

run_step '6/7 Sensitivity along y17' "$python_bin" sensitivity_analysis.py \
    --model "$ls_model" --slice-dim 17

run_step '7/7 Predict Arrokoth output' "$python_bin" predict_models.py \
    --input "$input_file" --model "$ls_model" --design-file "$design_file" \
    --training-inputs "$data_dir/y_samples.csv" --output "$prediction_file"

printf '\nPipeline complete.\nLS evaluation: results/evaluation_ls\nCS evaluation: results/evaluation_cs\nPredictions: %s\n' "$prediction_file"

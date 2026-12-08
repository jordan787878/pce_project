#!/usr/bin/env bash
# Run the README pipeline. All prerequisites are checked before results cleanup.
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$project_dir"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' \
        'Usage: bash run_pipeline.sh' \
        'Uses .venv/bin/python (override with PCE_PYTHON=/path/to/python).' \
        'Checks prepared data and configs before removing only the folders it rebuilds:' \
        'results/models_{ls,deg3_ls,ls_log,cs_log,cs_log_alg1,cs_deg3_log_alg1}, the matching results/evaluation_*' \
        'folders, results/sensitivity/pce_ls_first_N<max LS N>, results/sensitivity_ls_log,' \
        'and results/sensitivity_cs_log_alg1. Other result folders are left untouched.' \
        'Then runs LS fitting (degree 2 and 3), moment evaluation, and sensitivity,' \
        'and trains the log10 LS, log10 CS, log10 CS Algorithm 1 (degree 2 and 3) models used by' \
        'run_prediction_validation.sh, plus their sensitivity slices.' \
        'Finally overlays held-out validation errors (LS vs LS-log, CS-log fixed vs' \
        'adaptive residual) in results/comparison/.'
    exit 0
fi
if [[ $# -ne 0 ]]; then
    printf 'WARNING: Unexpected arguments. Use bash run_pipeline.sh --help.\n' >&2
    exit 1
fi

python_bin="${PCE_PYTHON:-$project_dir/.venv/bin/python}"
data_dir='data/new'
ls_config='configs/pce_ls_fitted_sample_size.json'
deg3_ls_config='configs/pce_deg3_ls_fitted_sample_size.json'
cs_config='configs/pce_cs_fitted_sample_size.json'
deg3_cs_config='configs/pce_deg3_cs_fitted_sample_size.json'
evaluation_config='configs/pce_evaluation.json'
# Draws whose status is not "ok" here are excluded from all training and evaluation.
mesh_log='data/project/meshes/generated/meshes.csv'
degree=2

warn_abort() {
    printf 'WARNING: %s\nNo results were cleaned; pipeline aborted.\n' "$1" >&2
    exit 1
}

[[ -x "$python_bin" ]] || warn_abort "Python environment not found: $python_bin. Create .venv and install requirements.txt first."
[[ -d "$data_dir" ]] || warn_abort "Prepare the data first: create $data_dir with y_samples.csv and u_samples.csv."

required_files=(
    "$data_dir/y_samples.csv" "$data_dir/u_samples.csv"
    "$ls_config" "$deg3_ls_config" "$cs_config" "$deg3_cs_config" "$evaluation_config" "$mesh_log"
    main.py evaluate_models.py sensitivity_analysis.py plot_validation_comparison.py
)
for path in "${required_files[@]}"; do
    [[ -s "$path" && -r "$path" ]] || warn_abort "Missing, empty, or unreadable prerequisite: $path. See README.md: Prepare the data."
done

printf '[Preflight] Checking dependencies, paired data (excluding failed draws), and sample sizes...\n'
# Print only the selected LS and CS sample counts to stdout; diagnostics go to stderr.
if ! sample_counts="$("$python_bin" - "$ls_config" "$deg3_ls_config" "$cs_config" "$deg3_cs_config" "$data_dir" \
    "$evaluation_config" "$degree" <<'PY'
import importlib.util
from pathlib import Path
import sys

try:
    for module in ('numpy', 'scipy', 'matplotlib', 'pandas', 'sklearn', 'spgl1'):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f'Missing dependency {module}; install requirements.txt in the selected environment')
    from utilities import load_samples
    from main import load_sample_sizes
    from evaluate_models import reference_data_dir

    ls_config, deg3_ls_config, cs_config, deg3_cs_config, data_dir, eval_config, degree = sys.argv[1:]
    y, u = load_samples(data_dir)
    if y.shape[1] < 17:
        raise ValueError('README sensitivity steps require input dimensions 15 and 17')
    ls_ns = load_sample_sizes(ls_config, len(u), 'LS')
    deg3_ls_ns = load_sample_sizes(deg3_ls_config, len(u), 'LS')
    cs_ns = load_sample_sizes(cs_config, len(u), 'CS')
    deg3_cs_ns = load_sample_sizes(deg3_cs_config, len(u), 'CS')
    if reference_data_dir(eval_config) != Path(data_dir).resolve():
        raise ValueError('Evaluation config data_dir must point to data/new, matching the fitting data')
    print(f'Preflight passed: {len(u)} paired samples, {y.shape[1]} inputs, degree {degree}; '
          f'LS N={ls_ns}; degree-3 LS N={deg3_ls_ns}; CS N={cs_ns}; degree-3 CS N={deg3_cs_ns}.', file=sys.stderr)
    print(max(ls_ns), max(cs_ns))
except Exception as error:
    print(f'WARNING: Preflight failed: {error}', file=sys.stderr)
    sys.exit(1)
PY
)"; then
    warn_abort 'Prepared data, configuration, or dependencies failed validation.'
fi

read -r model_n cs_model_n <<< "$sample_counts"
model_stem="pce_ls_first_N${model_n}"
ls_model="results/models_ls/models/${model_stem}.npz"
ls_log_model="results/models_ls_log/models/${model_stem}.npz"
cs_log_alg1_model="results/models_cs_log_alg1/models/pce_cs_first_N${cs_model_n}.npz"

# Scope deletions to project result folders. Never follow a redirected results root.
[[ ! -L results ]] || warn_abort 'results is a symlink; refusing to clean redirected outputs.'
[[ ! -e results || -d results ]] || warn_abort 'results exists but is not a directory.'
[[ ! -L results/sensitivity ]] || warn_abort 'results/sensitivity is a symlink; refusing to clean redirected outputs.'
# Only the folders this pipeline rebuilds are cleaned; every other result folder is kept.
cleanup_targets=()
for path in \
    results/models_ls results/models_deg3_ls results/models_ls_log results/models_cs_log \
    results/models_cs_log_alg1 results/models_cs_deg3_log_alg1 \
    results/evaluation_ls results/evaluation_deg3_ls results/evaluation_cs_deg3_log_alg1 \
    results/evaluation_ls_log results/evaluation_cs_log \
    results/evaluation_cs_log_alg1 "results/sensitivity/$model_stem" \
    results/sensitivity_ls_log results/sensitivity_cs_log_alg1; do
    [[ ! -L "$path" ]] || warn_abort "Refusing to clean symlink: $path"
    if [[ -d "$path" ]]; then
        cleanup_targets+=("$path")
    fi
done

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

run_step '1/19 Fit LS models' "$python_bin" main.py --method ls \
    --data-dir "$data_dir" --ls-config "$ls_config" --degree "$degree" \
    --output-dir results/models_ls

run_step '2/19 Evaluate LS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_ls/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_ls

run_step '3/19 Fit degree-3 LS models' "$python_bin" main.py --method ls \
    --data-dir "$data_dir" --ls-config "$deg3_ls_config" --degree 3 \
    --output-dir results/models_deg3_ls

run_step '4/19 Evaluate degree-3 LS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_deg3_ls/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_deg3_ls

run_step '5/19 Sensitivity along y15' "$python_bin" sensitivity_analysis.py \
    --model "$ls_model" --slice-dim 15

run_step '6/19 Sensitivity along y17' "$python_bin" sensitivity_analysis.py \
    --model "$ls_model" --slice-dim 17

# Models used by run_prediction_validation.sh (fit log10(count) for non-negative predictions).
run_step '7/19 Fit log10 LS models' "$python_bin" main.py --method ls \
    --data-dir "$data_dir" --ls-config "$ls_config" --degree "$degree" \
    --log_count --output-dir results/models_ls_log

run_step '8/19 Evaluate log10 LS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_ls_log/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_ls_log

run_step '9/19 Fit log10 CS models with SPGL1' "$python_bin" main.py --method cs \
    --cs-solver spgl1 --data-dir "$data_dir" --cs-config "$cs_config" \
    --degree "$degree" --log_count --output-dir results/models_cs_log

run_step '10/19 Evaluate log10 CS moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_cs_log/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_cs_log

run_step '11/19 Fit log10 CS models with SPGL1 and Algorithm 1' "$python_bin" main.py --method cs \
    --cs-solver spgl1 --data-dir "$data_dir" --cs-config "$cs_config" \
    --degree "$degree" --log_count --alg1 --output-dir results/models_cs_log_alg1

run_step '12/19 Evaluate log10 CS Algorithm 1 moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_cs_log_alg1/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_cs_log_alg1

run_step '13/19 Fit degree-3 log10 CS models with SPGL1 and Algorithm 1' "$python_bin" main.py --method cs \
    --cs-solver spgl1 --data-dir "$data_dir" --cs-config "$deg3_cs_config" \
    --degree 3 --log_count --alg1 --output-dir results/models_cs_deg3_log_alg1

run_step '14/19 Evaluate degree-3 log10 CS Algorithm 1 moments' "$python_bin" evaluate_models.py \
    --models-dir results/models_cs_deg3_log_alg1/models --data-dir "$data_dir" \
    --evaluation-config "$evaluation_config" --output-dir results/evaluation_cs_deg3_log_alg1

run_step '15/19 Sensitivity of log10 LS along y15' "$python_bin" sensitivity_analysis.py \
    --model "$ls_log_model" --slice-dim 15 --output-dir results/sensitivity_ls_log

run_step '16/19 Sensitivity of log10 LS along y17' "$python_bin" sensitivity_analysis.py \
    --model "$ls_log_model" --slice-dim 17 --output-dir results/sensitivity_ls_log

run_step '17/19 Sensitivity of log10 CS Algorithm 1 along y15' "$python_bin" sensitivity_analysis.py \
    --model "$cs_log_alg1_model" --slice-dim 15 --output-dir results/sensitivity_cs_log_alg1

run_step '18/19 Sensitivity of log10 CS Algorithm 1 along y17' "$python_bin" sensitivity_analysis.py \
    --model "$cs_log_alg1_model" --slice-dim 17 --output-dir results/sensitivity_cs_log_alg1

compare_validation() {
    "$python_bin" plot_validation_comparison.py --evaluations results/evaluation_ls \
        results/evaluation_ls_log --labels LS LS-log --title 'LS vs LS-log PCE' \
        --output results/comparison/ls_vs_ls_log_validation.png
    "$python_bin" plot_validation_comparison.py --evaluations results/evaluation_cs_log \
        results/evaluation_cs_log_alg1 \
        --labels 'CS-log, fixed residual' 'CS-log, adaptive residual (Alg. 1)' \
        --title 'CS-log PCE: fixed vs adaptive residual' \
        --output results/comparison/cs_log_vs_cs_log_alg1_validation.png
}
run_step '19/19 Compare held-out validation errors' compare_validation

# Warn if the configured sample sizes no longer produce the models the validation script expects.
missing_validation_models=()
while read -r _ model; do
    [[ -s "$model" ]] || missing_validation_models+=("$model")
done < <(sed -n "s/^  '\([^ ]*\) \(results\/[^']*\)'$/\1 \2/p" run_prediction_validation.sh)
if [[ ${#missing_validation_models[@]} -gt 0 ]]; then
    printf '\nWARNING: run_prediction_validation.sh expects models that were not built:\n' >&2
    printf '  %s\n' "${missing_validation_models[@]}" >&2
    printf 'Update the models array in run_prediction_validation.sh or the sample-size configs.\n' >&2
fi

printf '\nPipeline complete.\nLS evaluation: results/evaluation_ls, results/evaluation_deg3_ls\nLog10 evaluations: results/evaluation_ls_log, results/evaluation_cs_log, results/evaluation_cs_log_alg1, results/evaluation_cs_deg3_log_alg1\nSensitivity: results/sensitivity/%s, results/sensitivity_ls_log, results/sensitivity_cs_log_alg1\nValidation comparisons: results/comparison/ls_vs_ls_log_validation.png, results/comparison/cs_log_vs_cs_log_alg1_validation.png\nNext: bash run_prediction_validation.sh\n' "$model_stem"

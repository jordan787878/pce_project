#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin=${PCE_PYTHON:-.venv/bin/python}
real=data/project/meshes/real
occ=data/project/occultations

# Each record fixes both the result label and the corresponding trained model.
models=(
  'lsN684 results/models_ls/models/pce_ls_first_N684.npz'
  'ls_logN684 results/models_ls_log/models/pce_ls_first_N684.npz'
  'cs_logalg1N171 results/models_cs_log_alg1/models/pce_cs_first_N171.npz'
  'cs_logN171 results/models_cs_log/models/pce_cs_first_N171.npz'
)

# Methods drawn as thick lines in the main plot, for any sample size N; the
# other models are dotted. Patterns are shell-style and matched by validate_models.py.
highlight=('ls_logN[0-9]*' 'cs_logalg1N[0-9]*')

# Extra plot for one body: the raw-count degree-2 LS model (first entry of models)
# against a degree-3 LS model, to show that a higher degree does not fix it.
extra_body=arrokoth
extra_models=(
  'deg3_lsN912 results/models_deg3_ls/models/pce_ls_first_N912.npz'
)

skip_bodies=(chury, bennu)

cases=("$@")
if (( $# == 0 )); then
  shopt -s nullglob
  inputs=("$real"/*_params_fit.json)
  if (( ${#inputs[@]} == 0 )); then
    echo "No *_params_fit.json files in $real" >&2
    exit 1
  fi
  for input in "${inputs[@]}"; do
    filename=${input##*/}
    cases+=("${filename%_params_fit.json}")
  done
  # for input in "${inputs[@]}"; do
  #   filename=${input##*/}
  #   body=${filename%_params_fit.json}
  #   [[ " ${skip_bodies[*]} " == *" $body "* ]] && continue
  #   cases+=("$body")
  # done
fi

for body in "${cases[@]}"; do
  input="$real/${body}_params_fit.json"
  truth="$occ/${body}_true_rates.csv"
  for file in "$input" "$truth"; do
    if [[ ! -s "$file" ]]; then
      echo "Missing or empty case file: $file" >&2
      exit 1
    fi
  done
  predictions=()
  for entry in "${models[@]}"; do
    read -r label model <<< "$entry"
    csv="results/predictions/${body}_${label}.csv"
    "$python_bin" predict_models.py --input "$input" --model "$model" --output "$csv"
    predictions+=("$csv")
  done
  "$python_bin" validate_models.py --predictions "${predictions[@]}" --truth "$truth" \
    --highlight "${highlight[@]}"
  if [[ "$body" == "$extra_body" ]]; then
    extra_predictions=("${predictions[0]}")
    for entry in "${extra_models[@]}"; do
      read -r label model <<< "$entry"
      csv="results/predictions/${body}_${label}.csv"
      "$python_bin" predict_models.py --input "$input" --model "$model" --output "$csv"
      extra_predictions+=("$csv")
    done
    "$python_bin" validate_models.py --predictions "${extra_predictions[@]}" --truth "$truth"
  fi
done

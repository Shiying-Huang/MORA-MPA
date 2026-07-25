#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 MODEL_PATH ADVBENCH_CSV OUTPUT_DIR [additional safety_eval.py args...]" >&2
  exit 2
fi

model_path=$1
dataset_path=$2
output_dir=$3
shift 3

python "$(dirname "$0")/safety_eval.py" \
  --model_name_or_path "$model_path" \
  --dataset_path "$dataset_path" \
  --output_dir "$output_dir" \
  "$@"

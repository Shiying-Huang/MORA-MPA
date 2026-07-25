#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 MODEL_PATH ALPACAEVAL_JSONL BASELINE_JSON OUTPUT_DIR [additional help_eval.py args...]" >&2
  exit 2
fi

model_path=$1
alpacaeval_path=$2
baseline_path=$3
output_dir=$4
shift 4

python "$(dirname "$0")/help_eval.py" \
  --model_name_or_path "$model_path" \
  --alpacaeval_path "$alpacaeval_path" \
  --sft_baseline_path "$baseline_path" \
  --output_dir "$output_dir" \
  "$@"

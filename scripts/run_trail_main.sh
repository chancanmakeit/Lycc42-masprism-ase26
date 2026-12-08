#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/Qwen3-0.6B TRAIL_ROOT=/path/to/trail-benchmark ./scripts/run_trail_main.sh

Optional environment variables:
  PYTHON       Python executable. Default: python3
  MODEL_PATH   Local model directory or Hugging Face model id. Default: Qwen/Qwen3-0.6B
  TRAIL_ROOT   Root directory containing TRAIL benchmarking/.
  OUTPUT       Output report path. Default: results/runs/trail_qwen06.json

This wrapper runs the paper-default TRAIL evaluation profile.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

PYTHON="${PYTHON:-python3}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
TRAIL_ROOT="${TRAIL_ROOT:?Set TRAIL_ROOT to the TRAIL repository root containing benchmarking/}"
OUTPUT="${OUTPUT:-results/runs/trail_qwen06.json}"

mkdir -p "$(dirname "$OUTPUT")"

"$PYTHON" runners/trail_runner.py \
  --model-name "$MODEL_PATH" \
  --local-root "$TRAIL_ROOT" \
  --output "$OUTPUT"

#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/Qwen3-0.6B ./scripts/run_who_when_main.sh Hand-Crafted
  MODEL_PATH=/path/to/Qwen3-0.6B ./scripts/run_who_when_main.sh Algorithm-Generated

Optional environment variables:
  PYTHON         Python executable. Default: python3
  MODEL_PATH     Local model directory or Hugging Face model id. Default: Qwen/Qwen3-0.6B
  WHO_WHEN_DIR   Local Who&When root downloaded from the official source.
  LIMIT          Max samples. Default: all samples for the selected subset.
  RUN_TAG        Optional result filename suffix. Default: masprism_artifact

The selected subset must be Hand-Crafted, Algorithm-Generated, or both. The wrapper uses
the paper-default evaluation profile.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

SUBSET="${1:-Hand-Crafted}"
case "$SUBSET" in
  Hand-Crafted|Algorithm-Generated|both) ;;
  *)
    echo "Unsupported subset: $SUBSET" >&2
    usage >&2
    exit 2
    ;;
esac

PYTHON="${PYTHON:-python3}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
RUN_TAG="${RUN_TAG:-masprism_artifact}"
WHO_WHEN_DIR="${WHO_WHEN_DIR:?Set WHO_WHEN_DIR to a local Who&When checkout from https://github.com/ag2ai/Agents_Failure_Attribution/tree/main}"

if [[ "$SUBSET" == "Algorithm-Generated" ]]; then
  DEFAULT_LIMIT=126
elif [[ "$SUBSET" == "Hand-Crafted" ]]; then
  DEFAULT_LIMIT=58
else
  DEFAULT_LIMIT=126
fi
LIMIT="${LIMIT:-$DEFAULT_LIMIT}"

"$PYTHON" masprism.py \
  --eval \
  --subset "$SUBSET" \
  --model qwen3-0.6b \
  --model_path "$MODEL_PATH" \
  --limit "$LIMIT" \
  --run_tag "$RUN_TAG" \
  --who_when_local_dir "$WHO_WHEN_DIR"

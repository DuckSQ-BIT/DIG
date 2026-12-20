#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
CKPT_DIR=${1:-checkpoints/DIG}
exec bash scripts/eval.sh "$CKPT_DIR" libero_dig_unseen "${@:2}"

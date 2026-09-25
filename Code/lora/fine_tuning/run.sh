#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_DIR="${RUN_DIR:-$DIR/runs/lora_d1_d4_v1}"
export PYTHONPATH="$DIR/src${PYTHONPATH:+:$PYTHONPATH}"
python "$DIR/src/preflight.py"
python "$DIR/src/prepare_train_data.py" --run-dir "$RUN_DIR"
python "$DIR/src/train_adapters.py" --run-dir "$RUN_DIR"

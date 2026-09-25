#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_DIR="${RUN_DIR:-$DIR/runs/lora_d1_d4_v1}"
export PYTHONPATH="$DIR/src${PYTHONPATH:+:$PYTHONPATH}"
python "$DIR/src/generate_d1_d4.py" --run-dir "$RUN_DIR"
python "$DIR/src/export_outputs.py" --run-dir "$RUN_DIR"

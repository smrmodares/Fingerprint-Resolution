#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$DIR/fine_tuning/run.sh"
bash "$DIR/generation/run.sh"

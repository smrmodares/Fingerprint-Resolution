#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
exec python "$DIR/run_campaign.py" --repo-root "$ROOT" --models-file "$DIR/models.json" --legacy-aliases "$DIR/legacy_aliases.json" --no-push "$@"

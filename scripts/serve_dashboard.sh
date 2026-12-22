#!/usr/bin/env bash
# Launch the Space -> Air -> Sea Interdiction Tasking Dashboard locally.
# Automatically seeds outputs/fusion/fusion_events.sqlite on first run.
set -euo pipefail

PORT="${PORT:-8090}"
HOST="${HOST:-127.0.0.1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT"
if [[ ! -f "outputs/fusion/fusion_events.sqlite" ]]; then
  echo "Seeding fusion_events.sqlite ..."
  python3 scripts/run_interdiction_demo.py
fi

echo "Starting RADAR-HSI dashboard at http://${HOST}:${PORT}"
exec python3 -m uvicorn src.fusion.dashboard:app --host "$HOST" --port "$PORT"

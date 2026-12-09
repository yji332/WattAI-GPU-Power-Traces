#!/usr/bin/env bash
# Example: bash scripts/run_workload.sh --workload train_imagenet100.py -- --precision bf16
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN="${GPU_PROFILE_PYTHON:-python3}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/node_agent.py" "$@"

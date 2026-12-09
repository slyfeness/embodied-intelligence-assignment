#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
export TF_CPP_MIN_LOG_LEVEL=1
case "${1:-}" in
  --smoke)
    "$GRID_PY" -m brax_diagnostics.smoke brax_diagnostics/data/preflight
    ;;
  --train)
    "$GRID_PY" -m brax_diagnostics.run_native brax_diagnostics/data/dev9001
    ;;
  --all)
    "$GRID_PY" -m brax_diagnostics.smoke brax_diagnostics/data/preflight
    "$GRID_PY" -m brax_diagnostics.run_native brax_diagnostics/data/dev9001
    ;;
  *)
    echo 'Usage: launch.sh --smoke | --train | --all' >&2
    exit 2
    ;;
esac

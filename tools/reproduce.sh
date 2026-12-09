#!/bin/bash
# Execute on an allocated four-GPU worker, or inside the selected scheduler.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
phase="${1:-}"
case "$phase" in
    smoke|smoke-eval|development|development-eval|formal|formal-eval) ;;
    *) printf '%s\n' "Usage: bash tools/reproduce.sh {smoke|smoke-eval|development|development-eval|formal|formal-eval}" >&2; exit 2 ;;
esac
source tools/runtime.sh
if ! test -r vendor/playground/LICENSE; then
    echo "Unpack the pinned upstream bundle first (README.md)." >&2
    exit 2
fi
exec "$GRID_PY" -m tools.phase "$phase"

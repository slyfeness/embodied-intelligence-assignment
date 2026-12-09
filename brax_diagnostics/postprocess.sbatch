#!/usr/bin/env bash
#SBATCH --job-name=go1-brax-evidence
#SBATCH --account=professors
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cpu
if [[ "${1:-}" = --static-check ]]; then
    "$GRID_PY" - <<'PY'
import ast
from pathlib import Path
for script in Path("brax_diagnostics").glob("*.py"):
    ast.parse(script.read_text(), filename=str(script))
print("Python syntax verified")
PY
    exit
fi
test -s brax_diagnostics/data/eval/100/receipt.json
"$GRID_PY" -m brax_diagnostics.analyze
"$GRID_PY" -m brax_diagnostics.package

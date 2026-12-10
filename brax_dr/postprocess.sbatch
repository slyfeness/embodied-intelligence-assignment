#!/usr/bin/env bash
#SBATCH --job-name=go1-dr-results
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
"$GRID_PY" -m brax_dr.summarize
"$GRID_PY" -m brax_dr.package
"$GRID_PY" -m brax_dr.report

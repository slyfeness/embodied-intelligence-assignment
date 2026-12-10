#!/usr/bin/env bash
#SBATCH -A professors
#SBATCH -p gre
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 0:10:00
set -euo pipefail
source tools/runtime.sh
export JAX_PLATFORMS=cpu
"$GRID_PY" -m paper_course.metrics --boundary-only
"$GRID_PY" -m paper_course.figures --boundary-only

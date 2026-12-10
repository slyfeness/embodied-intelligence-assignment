#!/usr/bin/env bash
#SBATCH --job-name=go1-paper-pack
#SBATCH -A professors
#SBATCH -p gre
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 0:55:00
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PYTHONPATH:/file_storage01/home/weiyu/lanyi/reports/go1-grid-cleanup-20261209/upstream/pdf_lib"
"$GRID_PY" - <<'PYV'
import importlib.metadata as md
import json
from pathlib import Path
import sys
names=("brax","jax","jaxlib","mujoco","mujoco-mjx","flax","optax","numpy","torch","opencv-python-headless","matplotlib","pymupdf")
versions={}
for k in names:
    try:
        versions[k]=md.version(k)
    except md.PackageNotFoundError:
        versions[k]=None
Path("paper_course/configs/report_and_export_versions.json").write_text(json.dumps(
    dict(python=sys.version,packages=versions),indent=2)+"\n")
PYV
"$GRID_PY" -m paper_course.metrics
"$GRID_PY" -m paper_course.figures
"$GRID_PY" -m paper_course.report
"$GRID_PY" -m paper_course.package

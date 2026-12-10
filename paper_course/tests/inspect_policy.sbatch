#!/usr/bin/env bash
#SBATCH -A professors
#SBATCH -p gre
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0:05:00
set -euo pipefail
source tools/runtime.sh
export JAX_PLATFORMS=cpu
"$GRID_PY" - <<'PY'
from brax.io import model
import jax
p=model.load_params('/file_storage01/home/weiyu/lanyi/projects/go1_native_brax_domain_randomization/brax_dr/data/seed_101/checkpoints/p100.params')
for i,x in enumerate(p[:2]):
 print(i)
 for path,a in jax.tree.leaves_with_path(x):
  print(jax.tree_util.keystr(path),a.shape,a.dtype)
import pymupdf
print('PDF engine',pymupdf.VersionBind)
PY

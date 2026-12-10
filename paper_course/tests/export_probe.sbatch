#!/usr/bin/env bash
#SBATCH -A professors
#SBATCH -p gre
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 0:10:00
set -euo pipefail
source tools/runtime.sh
export JAX_PLATFORMS=cpu
"$GRID_PY" - <<'PY'
from pathlib import Path
import numpy as np
from brax.io import model
import torch
import jax
import jax.numpy as jp
from paper_course.evaluate import load_policy
from paper_course.export_policy import ExportedActor
torch.set_num_threads(2)
base=Path('/file_storage01/home/weiyu/lanyi/projects/go1_native_brax_domain_randomization/brax_dr/data')
for seed in (101,202,303):
 p=base/f'seed_{seed}'
 params=model.load_params(p/'checkpoints/p100.params')
 with np.load(p/'inference_probe.npz') as d:
  actor=torch.jit.script(ExportedActor(params,np.zeros(12,np.float32)).eval())
  with torch.inference_mode():
   out=actor(torch.from_numpy(d['state'])).numpy()
  obs={k:jp.asarray(d[k]) for k in ("state","privileged_state")}
  with jax.default_matmul_precision("highest"):
   native=jax.jit(load_policy(params,obs,12))(obs,jax.random.PRNGKey(0))[0]
  np.testing.assert_allclose(out,np.asarray(native),rtol=0,atol=2e-6)
  print(seed,'export vs native float32',float(np.max(np.abs(out-np.asarray(native)))),
        'GPU default recorded vs float32',float(np.max(np.abs(d['actions']-np.asarray(native)))))

PY

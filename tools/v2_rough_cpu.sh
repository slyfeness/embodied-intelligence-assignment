#!/bin/bash
set -euo pipefail
source tools/runtime.sh
export JAX_PLATFORMS=cpu
export CUDA_VISIBLE_DEVICES=""
if [ "$1" = "diagnostic" ]; then
    i="${SLURM_ARRAY_TASK_ID:?}"
    seeds=(9021 9021 9021 9022 9022 9022)
    caps=(16 16 32 16 16 32)
    repeats=(a b a a b a)
    exec "$PY" -m eval.evaluate --phase dev --group BASE --seed "${seeds[i]}" \
        --variant track2_base850_half_lr --scenario rough --diagnostic-rough-iterations 384 \
        --rough-backend jax --rough-solver-iterations "${caps[i]}" --diagnostic-repeat "${repeats[i]}" --device cpu
fi
if [ "$1" = "formal" ]; then
    i="${SLURM_ARRAY_TASK_ID:?}"
    groups=(B0 B1 B2 B3)
    seeds=(404 505 606 707 808)
    exec "$PY" -m eval.evaluate --phase push --group "${groups[i%4]}" --seed "${seeds[i/4]}" --scenario rough --device cpu
fi
exit 2

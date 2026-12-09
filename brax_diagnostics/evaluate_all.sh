#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
test -s brax_diagnostics/data/dev9001/TRAINING_COMPLETE.json
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
test "${#gpus[@]}" -eq 4
percent=(25 50 75 100)
pids=()
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" "$GRID_PY" -m brax_diagnostics.assay "${percent[$i]}" brax_diagnostics/data \
        >"brax_diagnostics/logs/assay_p${percent[$i]}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

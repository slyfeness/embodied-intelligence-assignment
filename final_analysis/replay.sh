#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
methods=(BASE B G)
pids=()
for i in 0 1 2; do
  method=${methods[$i]}
  if [[ -n "${GO1_REPLAY_ONLY:-}" && "$method" != "$GO1_REPLAY_ONLY" ]]; then continue; fi
  CUDA_VISIBLE_DEVICES="${cards[$i]}" "$GRID_PY" -m final_analysis.replay "$method" >"final_analysis/control/replay_$method.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

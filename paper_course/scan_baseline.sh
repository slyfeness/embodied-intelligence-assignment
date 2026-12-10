#!/usr/bin/env bash
set -euo pipefail
source tools/runtime.sh
export JAX_PLATFORMS=cuda,cpu
baseline=/file_storage01/home/weiyu/lanyi/projects/go1_native_brax_domain_randomization/brax_dr/data
IFS=, read -ra d <<< "$CUDA_VISIBLE_DEVICES"
test "${#d[@]}" -eq 4
seeds=(101 202 303)
pids=()
for i in 0 1 2; do
  seed=${seeds[$i]}
  CUDA_VISIBLE_DEVICES=${d[$i]} "$GRID_PY" -m paper_course.evaluate "$baseline/seed_$seed/checkpoints/p100.params" \
    "paper_course/data/boundary_$seed" --config paper_course/configs/provisional.json \
    --scenarios expanded fundamental >"paper_course/logs/boundary_$seed.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

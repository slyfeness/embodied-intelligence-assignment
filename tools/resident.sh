#!/bin/bash
set -euo pipefail
project="$(pwd -P)"
phase="$1"
allocation=214928
lock=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
ready=/file_storage01/home/weiyu/lanyi/reports/SHARED_GPU_RESIDENT/READY_214928.txt
test -s "$ready"
grep -q '^mode=allocation_only_no_model$' "$ready"
while :; do
    result=0
    srun --jobid="$allocation" --overlap --exact --chdir="$project" -N1 -n1 -c24 --gres=gpu:4 \
        bash "$lock" bash -c 'source tools/runtime.sh; exec "$GRID_PY" -m tools.phase "$1"' go1-grid "$phase" || result=$?
    if test "$result" != 75; then exit "$result"; fi
    sleep 20
done

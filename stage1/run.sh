#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
allocation=214928
shared=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
test -s /file_storage01/home/weiyu/lanyi/reports/SHARED_GPU_RESIDENT/READY_214928.txt
while true; do
    result=0
    srun --jobid="$allocation" --overlap --exact --chdir="$PWD" -N1 -n1 -c24 --gres=gpu:4 \
        bash "$shared" bash -c 'source tools/runtime.sh; exec "$GRID_PY" -m stage1.dispatch "$1"' go1-native "$1" || result=$?
    if test "$result" != 75; then exit "$result"; fi
    sleep 15
done

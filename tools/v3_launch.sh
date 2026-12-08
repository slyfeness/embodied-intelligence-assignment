#!/bin/bash
set -euo pipefail
export GO1_PROJECT="${GO1_PROJECT:-/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v3-rootcause-20261208}"
cd "$GO1_PROJECT"
allocation="$1"
shift
shared=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
while :; do
    set +e
    srun --jobid="$allocation" --overlap --exact -N1 -n1 -c24 --gres=gpu:4 bash "$shared" bash -c 'source tools/runtime.sh; exec "$PY" -m "$@"' v3 "$@"
    status=$?
    set -e
    if [ "$status" != 75 ]; then exit "$status"; fi
    sleep 20
done

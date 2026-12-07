#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v2-20261207
cd "$F"
allocation="$1"
shift
shared=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
srun --jobid="$allocation" --overlap --exact -N1 -n1 -c24 --gres=gpu:4 bash "$shared" bash tools/v2_run.sh "$@"

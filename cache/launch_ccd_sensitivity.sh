#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
until test -s results/episodes/B1_101_S3.json; do sleep 5; done
until ! squeue --steps -h -j 207439 -o %i | grep -Fxq 207439.118; do sleep 6; done
shared=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
srun --jobid=207439 --overlap --exact -N1 -n1 -c24 --gres=gpu:4 bash "$shared" bash "$F/cache/ccd_sensitivity.sh"

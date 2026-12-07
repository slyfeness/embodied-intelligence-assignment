#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
phase=$1
install=$2
asset=$3
allocation=$4
shared=/persist_data/home/weiyu/lanyi/projects/ledger-grpo-pilot/control/resident-4gpu-pool-20261129/with_four_gpus.sh
exec 8>>results/launcher.lock
flock -n 8 || { echo 'Go1 launch already active'; exit 75; }
for kind in 'DEPS_OK' 'ASSETS_OK'; do
    if [ "$kind" = ASSETS_OK ]; then prereq="$asset"; else prereq="$install"; fi
    until [ -e "results/$kind" ]; do
        state=$(sacct -X -n -P -j "$prereq" --format=State | head -1)
        case "$state" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|COMPLETED*)
            echo "Preparation $prereq ended at $state before $kind"
            exit 1
            ;;
        esac
        sleep 10
    done
done
while :; do
    set +e
    srun --jobid="$allocation" --overlap --exact -N1 -n1 -c24 --gres=gpu:4 bash "$shared" bash "tools/$phase.sh"
    rc=$?
    set -e
    if [ "$rc" != 75 ]; then exit "$rc"; fi
    sleep 45
done


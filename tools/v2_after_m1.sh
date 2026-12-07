#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v2-20261207
step=$1
shift
test -n "$step"
if [ "$#" -eq 0 ]; then set -- tools.v2_stage1 --develop --formal; fi
while :; do
    status="$(sacct -n -P -j "$step" --format=State | head -1)"
    case "$status" in
        COMPLETED) break;;
        FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_MEMORY*) echo "Prerequisite $step ended $status"; exit 1;;
    esac
    sleep 8
done
exec bash tools/v2_launch.sh "${step%%.*}" "$@"

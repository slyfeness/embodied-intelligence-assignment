#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
while :; do
    status="$(sacct -n -P -j 207439.117 --format=State | head -1)"
    case "$status" in
        COMPLETED|FAILED) break;;
        CANCELLED*|NODE_FAIL*|TIMEOUT*) exit 1;;
    esac
    sleep 8
done
while ! flock -n results/launcher.lock true; do sleep 2; done
mkdir -p results/episodes_pre_workspace_fix/traces
for f in results/episodes/*_S3.{json,csv} results/traces/*_S3.npz; do
    test -f "$f" || continue
    if [[ "$f" == results/traces/* ]]; then
        mv -- "$f" results/episodes_pre_workspace_fix/traces/
    else
        mv -- "$f" results/episodes_pre_workspace_fix/
    fi
done
exec bash tools/launch.sh pipeline 213385 213378 207439

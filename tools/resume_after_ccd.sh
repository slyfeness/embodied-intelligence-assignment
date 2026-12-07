#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
while :; do
    state="$(sacct -n -P -j 207439.115 --format=State | head -1)"
    case "$state" in
        COMPLETED|FAILED) break;;
        CANCELLED*|TIMEOUT*|NODE_FAIL*) exit 1;;
    esac
    sleep 8
done
while ! flock -n results/launcher.lock true; do sleep 3; done
exec bash tools/launch.sh pipeline 213385 213378 207439

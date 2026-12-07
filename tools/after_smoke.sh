#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
while [ ! -f results/SMOKE_OK ]; do
    state="$(sacct -n -P -j 207439.113 --format=State | head -1)"
    case "$state" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|COMPLETED*)
        echo "Smoke exit $state without marker. The formal pipeline has not started."
        exit 1
        ;;
    esac
    sleep 12
done
# The prior step releases its process lock just after the completion marker.
while ! flock -n results/launcher.lock true; do sleep 3; done
exec bash tools/launch.sh pipeline 213385 213378 207439

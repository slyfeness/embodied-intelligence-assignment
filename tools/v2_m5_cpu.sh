#!/bin/bash
set -euo pipefail
source tools/runtime.sh
"$PY" -m tools.v2_verify_ledger &
training=$!
"$PY" -m tools.v2_plots &
plot=$!
wait "$training"
wait "$plot"
"$PY" -m tools.v2_report

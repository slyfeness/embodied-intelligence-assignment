#!/bin/bash
set -euo pipefail
export GO1_PROJECT=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v7-20261209
cd "$GO1_PROJECT"
test -s "logs/tests-$(cat tests.job).log"
grep -q '^OK$' "logs/tests-$(cat tests.job).log"
while :; do
    if test -s logs/queues/V7_replay/receipt.json; then break; fi
    if ! kill -0 "$(cat replay_dispatcher.pid)" 2>/dev/null; then
        test -s logs/queues/V7_replay/receipt.json || exit 2
    fi
    sleep 10
done
source tools/runtime.sh
"$PY" -c 'from go1study.project import ROOT,load_json; data=load_json(ROOT/"logs/queues/V7_replay/receipt.json"); assert len(data["done"])==5 and not data["failures"]; assert (ROOT/"results/learnability_analysis/per_seed_correlations.csv").is_file()'
bash tools/v3_launch.sh 214928 tools.v7_jobs qualification
bash tools/v3_launch.sh 214928 tools.v7_jobs smoke-train
bash tools/v3_launch.sh 214928 tools.v7_jobs shared-probes
"$PY" -m tools.v7_control plan
bash tools/v3_launch.sh 214928 tools.v7_jobs train

#!/bin/bash
set -euo pipefail
export GO1_PROJECT=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum/v7-20261209
cd "$GO1_PROJECT"
source tools/runtime.sh
receipt=logs/queues/V7_v7_train_plan/receipt.json
while [[ ! -s "$receipt" ]]; do
    if ! kill -0 "$(cat control_dispatcher.pid)" 2>/dev/null; then
        test -s "$receipt" || exit 3
    fi
    sleep 12
done
"$PY" -c 'from go1study.project import load_json; import sys; d=load_json(sys.argv[1]); assert len(d["done"])==8 and not d["failures"]' "$receipt"
sum() { sbatch --wait -o "$GO1_PROJECT/logs/gate-%j.log" "$GO1_PROJECT/aggregate.sbatch" --strict; }
gate() { "$PY" -c 'from go1study.project import ROOT,load_json; import sys; g=load_json(ROOT/"results/summary/gates.json"); raise SystemExit(not g.get(sys.argv[1],{}).get(sys.argv[2],False))' "$@"; }
sum
if gate d2 add; then
    "$PY" -m tools.v7_control plan --arms D2
    bash tools/v3_launch.sh 214928 tools.v7_jobs train --plan v7_D2_plan.json
    sum
fi
if gate m3 add_A1; then
    "$PY" -m tools.v7_control plan --arms A1
    bash tools/v3_launch.sh 214928 tools.v7_jobs train --plan v7_A1_plan.json
    sum
    if gate m4 add_A2; then
        "$PY" -m tools.v7_control plan --arms A2
        bash tools/v3_launch.sh 214928 tools.v7_jobs train --plan v7_A2_plan.json
        sum
    fi
fi
echo "V7 training gates reached terminal state"

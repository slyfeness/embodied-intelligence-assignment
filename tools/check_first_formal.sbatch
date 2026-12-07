#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
source tools/runtime.sh
"$PY" - <<'PY'
from go1study.project import ROOT, config, load_json, write_json
from tools.validate_training import verify_run
a=load_json(ROOT/'results/source_audit.json')
b=load_json(ROOT/'configs/training_budget.json')
rows=[]
for group,seed in [('B0',9001),('B2',202)]:
    out=ROOT/'logs/train'/group/str(seed)
    r=verify_run(out,config(),group,b['updates'],b['steps_per_update'],a['episode_length'])
    print(r,flush=True)
    rows.append(r)
write_json(ROOT/'results/training_validation_first.json',rows)
PY

#!/bin/bash
set -euo pipefail
F=/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum
cd "$F"
source tools/runtime.sh
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "$PY" - <<'PY'
import csv
import sys
from eval import evaluate, simulation
from go1study.project import ROOT, digest, load_json, write_json

official_physics=ROOT/"configs/eval_physics.json"
original=simulation.load_json
def diagnostic_load(path):
    value=original(path)
    if path==official_physics:
        return {**value,"rough_ccd_iterations":192}
    return value
simulation.load_json=diagnostic_load
sys.argv=["verify","--group","B1","--seed","101","--scene","S3","--limit","100"]
evaluate.main()

def rows(path):
    with (ROOT/path).open() as stream:
        return list(csv.DictReader(stream))

formal=rows("results/episodes/B1_101_S3.csv")
diagnostic=rows("results/verification/B1_101_S3.csv")
assert len(formal)==len(diagnostic)==100
disagreements={}
for field in ("episode","success","failed","steps"):
    disagreements[field]=sum(a[field]!=b[field] for a,b in zip(formal,diagnostic))
deviations={}
for field in ("fixed_horizon_rmse","roll_rms_deg","pitch_rms_deg","mean_action_delta"):
    values=[abs(float(a[field])-float(b[field])) for a,b in zip(formal,diagnostic)]
    deviations[field]={"max_abs":max(values),"mean_abs":sum(values)/len(values)}
write_json(ROOT/"results/verification/numerics_B1_101_S3.json",{
    "formal_ccd_iterations":load_json(official_physics)["rough_ccd_iterations"],
    "diagnostic_ccd_iterations":192,
    "episodes":len(formal),"different_outcomes":disagreements,"metric_absolute_differences":deviations,
    "manifest_sha256":digest(ROOT/"configs/eval_manifest.json"),
    "diagnostic_only":True,
})
PY

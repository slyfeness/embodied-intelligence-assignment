#!/bin/bash
set -euo pipefail
export GO1_PROJECT="$PWD" JAX_PLATFORMS=cpu MUJOCO_GL=disable
source tools/runtime.sh
"$PY" -m unittest discover -s tests
"$PY" - <<'PY'
from pathlib import Path
import json
import subprocess
from tools.v6_exposure import exposure

from go1study.project import digest,load_json,write_json
tracked=subprocess.check_output(["git","-C","source","status","--porcelain"],text=True).splitlines()
for line in tracked:
    name=line[3:].strip()
    if name.endswith(".py"):
        p=Path("source")/name
        compile(p.read_bytes(),str(p),"exec")
check=[]
for label,seed in (("D2SMOKE",9021),("B1PSMOKE",9022)):
    folder=Path("logs/diagnostic")/label/str(seed)
    r=load_json(folder/"receipt.json")
    assert r["completed_updates"]==3 and r["probe_rounds"]==2 and not r["probe_numerical_episodes"]
    it=load_json(folder/"sampling_decisions.json")
    assert [a["update"] for a in it]==[0,2] and [a["version"] for a in it]==[0,1]
    assert not it[0]["probe"]["training_snapshot_verified"] and it[1]["probe"]["training_snapshot_verified"]
    for x in it:
        p=x["probe"]
        k=Path("results/probe_smoke")/label/f"{x['update']:04d}"/"episodes.csv"
        assert digest(k)==p["episodes_sha256"] and p["isolation_verified"] and p["optimizer_steps"]==0
    groups=exposure(label,seed,"smoke")
    assert sum(a["used_control_steps"] for a in groups)==3*24*128
    check.append({"label":label,"ppo_steps":3*24*128,"probe_rounds":2,"probe_steps":r["probe_environment_steps"],
                  "training_and_probe_states_isolated":True,"version_boundaries_verified":True,"probe_rows":36})
write_json("results/v6_smoke_gate.json",{"passed":True,"runs":check})
print("V6 integrated smoke passed",check,flush=True)
PY

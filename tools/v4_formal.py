"""Run only qualified V4 formal stages, using the original Slurm GPU worker."""
import argparse
import json
import os
import subprocess
import sys

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_grid import run_grid
from tools.v4_eval import SPEC
from tools.v4_gates import formal_seed_lock

PLAN="v4_formal_plan.json"


def call(module,*arguments,env=None):
    subprocess.run([sys.executable,"-m",module,*map(str,arguments)],check=True,env=env)


def model(label,seed,action,scenario="flat"):
    if label!="BASE" and not label.endswith(f"_{seed}"):
        raise ValueError("A formal condition label must agree with the requested seed")
    if action=="base":
        call("go1study.training","--phase","base","--group","BASE","--seed",seed,"--v4")
        call("tools.v4_eval","--cohort","base","--label","BASE","--seed",seed)
    elif action=="test":
        assert (label,seed) in approved_test_set()
        if label!="BASE":
            assert label in formal_plan()
        if scenario=="rough":
            # The imported upstream training module sets EGL in this process.
            # Pin the renderer choice again before importing MuJoCo in the child.
            call("tools.v4_eval","--cohort","formal","--label",label,"--seed",seed,"--scenario","rough",
                 env=dict(os.environ,MUJOCO_GL="disable"))
        else:
            call("tools.v4_eval","--cohort","formal","--label",label,"--seed",seed,"--scenario",scenario,"--extras")
    else:
        item=formal_plan()[label]
        assert item["seed"]==seed
        root=ROOT/"logs/diagnostic"/label/str(seed)
        root.mkdir(parents=True,exist_ok=True)
        status=root/"formal_worker_status.json"
        try:
            call("go1study.rootcause_updates","--v4-plan",PLAN,"--label",label)
        except subprocess.CalledProcessError as error:
            disposition="numerical_training_failure" if (root/"numerical_anomaly.json").is_file() else "training_error"
            write_json(status,{"label":label,"seed":seed,"status":disposition,"return_code":error.returncode})
            raise
        try:
            call("tools.v4_eval","--cohort","base","--label",label,"--seed",seed)
        except subprocess.CalledProcessError as error:
            write_json(status,{"label":label,"seed":seed,"status":"diagnostic_evaluation_error","return_code":error.returncode})
            raise
        write_json(status,{"label":label,"seed":seed,"status":"completed"})

def formal_plan():
    gate=load_json(ROOT/"results/v4_base_gate.json")
    assert gate["passed"]
    stable=load_json(ROOT/"results/v4_stable.json")
    assert stable["passed"]
    spec=load_json(SPEC)
    runs={}
    for seed in gate["eligible"]:
        for group in spec["groups"]:
            if group!="BASE":
                runs[f"{group}_{seed}"]={"seed":seed,"group":"B1" if group=="C0" else group,
                                         "may_push":group!="C0","updates":spec["stage2_updates"],
                                         "learning_rate":stable["learning_rate"],"epochs":stable["epochs"]}
    plan={"cohort":"formal","checks":spec["checkpoints"],"stable_receipt_sha256":digest(ROOT/"results/v4_stable.json"),
          "base_gate_sha256":digest(ROOT/"results/v4_base_gate.json"),"runs":runs}
    p=ROOT/"configs"/PLAN
    if p.exists():
        assert load_json(p)==plan
    else:
        write_json(p,plan)
    return runs


def terminal_ledger():
    plan=formal_plan()
    gate=load_json(ROOT/"results/v4_base_gate.json")
    records=[{"label":"BASE","group":"BASE","seed":i,"status":"completed","evaluable":True}
             for i in gate["eligible"]]
    for label,item in plan.items():
        seed=item["seed"]
        folder=ROOT/"logs/diagnostic"/label/str(seed)
        path=folder/"formal_worker_status.json"
        worker=load_json(path) if path.exists() else {"status":"pending_or_interrupted"}
        training=(folder/"receipt.json").is_file()
        checkpoint=ROOT/"results/v4/base"/label/str(seed)/"1000_flat.json"
        if training and checkpoint.exists():
            with (folder/"ppo_updates.jsonl").open() as f:
                errors=[r["update"] for r in map(json.loads,f) if not r["finite_update"]]
            records.append({"label":label,"group":label.split("_")[0],"seed":seed,
                            "status":"completed_with_nonfinite_update" if errors else "completed",
                            "evaluable":True,"nonfinite_updates":errors})
        elif worker["status"]=="numerical_training_failure":
            records.append({"label":label,"group":label.split("_")[0],"seed":seed,"status":worker["status"],
                            "evaluable":False,"evidence":str((folder/"numerical_anomaly.json").relative_to(ROOT))})
        else:
            raise RuntimeError(f"Untallied formal branch {label}: {worker['status']}. Resolve it before starting M4.")
    write_json(ROOT/"results/v4_formal_terminal.json",{"records":records,"planned_models":len(records),
               "evaluable_models":sum(r["evaluable"] for r in records)})
    return records


def approved_test_set():
    gate=load_json(ROOT/"results/v4_formal_terminal.json")
    return [(r["label"],r["seed"]) for r in gate["records"] if r["evaluable"]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("base","push","ledger","test"))
    p.add_argument("--label")
    p.add_argument("--seed",type=int)
    p.add_argument("--scenario",choices=("flat","rough"),default="flat")
    p.add_argument("--limit",type=int)
    p.add_argument("--slots",type=int,choices=(1,2),default=1)
    p.add_argument("--batch",default="full")
    a=p.parse_args()
    assert load_json(ROOT/"results/v4_stable.json")["passed"]
    if a.label:
        model(a.label,a.seed,a.action,a.scenario)
        return
    if a.action=="ledger":
        terminal_ledger()
        return
    if a.action=="base":
        sets=[("BASE",i) for i in formal_seed_lock()
              if not (ROOT/"results/v4/base/BASE"/str(i)/"0850_flat.json").exists()]
    elif a.action=="push":
        sets=[(name,row["seed"]) for name,row in formal_plan().items()
              if not (ROOT/"results/v4/base"/name/str(row["seed"])/"1000_flat.json").is_file()
              and not ((ROOT/"logs/diagnostic"/name/str(row["seed"])/"numerical_anomaly.json").is_file() and
                       (ROOT/"logs/diagnostic"/name/str(row["seed"])/"formal_worker_status.json").is_file() and
                       load_json(ROOT/"logs/diagnostic"/name/str(row["seed"])/"formal_worker_status.json")["status"]=="numerical_training_failure")]
    else:
        sets=approved_test_set()
        if a.scenario=="rough":
            index=int(os.environ["SLURM_ARRAY_TASK_ID"])
            label,seed=sets[index]
            model(label,seed,"test","rough")
            return
    if a.limit:
        sets=sets[:a.limit]
    if not sets:
        print("No pending runs under the frozen V4 stage",a.action)
        return
    if a.action=="test":
        trace_seed=next((s for g,s in sets if g=="BASE" and (f"B1_{s}",s) in sets and (f"B2_{s}",s) in sets),None)
        jobs=[(f"{g}-{s}","tools.v4_eval",["--cohort","formal","--label",g,"--seed",str(s),"--extras",
                                           *(["--trace"] if g in ("BASE",f"B1_{s}",f"B2_{s}") and s==trace_seed else [])]) for g,s in sets]
    else:
        jobs=[(f"{g}-{s}","tools.v4_formal",[a.action,"--label",g,"--seed",str(s)]) for g,s in sets]
    run_grid(f"V4-formal-{a.action}-{a.batch}",jobs,slots=a.slots)


if __name__=="__main__":
    main()

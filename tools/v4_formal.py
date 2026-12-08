"""Run only qualified V4 formal stages, using the original Slurm GPU worker."""
import argparse
import subprocess
import sys

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_grid import run_grid
from tools.v4_eval import SPEC
from tools.v4_gates import formal_seed_lock

PLAN="v4_formal_plan.json"


def call(module,*arguments):
    subprocess.run([sys.executable,"-m",module,*map(str,arguments)],check=True)


def model(label,seed,action,scenario="flat"):
    if label!="BASE" and not label.endswith(f"_{seed}"):
        raise ValueError("A formal condition label must agree with the requested seed")
    if action=="base":
        call("go1study.training","--phase","base","--group","BASE","--seed",seed,"--v4")
        call("tools.v4_eval","--cohort","base","--label","BASE","--seed",seed)
    elif action=="test":
        if label!="BASE":
            assert label in formal_plan()
        call("tools.v4_eval","--cohort","formal","--label",label,"--seed",seed,"--scenario",scenario,
             *(("--extras",) if scenario=="flat" else ()))
    else:
        assert label in formal_plan() and formal_plan()[label]["seed"]==seed
        call("go1study.rootcause_updates","--v4-plan",PLAN,"--label",label)
        call("tools.v4_eval","--cohort","base","--label",label,"--seed",seed)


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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("base","push","test"))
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
    if a.action=="base":
        sets=[("BASE",i) for i in formal_seed_lock()
              if not (ROOT/"results/v4/base/BASE"/str(i)/"0850_flat.json").exists()]
    elif a.action=="push":
        sets=[(name,row["seed"]) for name,row in formal_plan().items()
              if not (ROOT/"results/v4/base"/name/str(row["seed"])/"1000_flat.json").is_file()]
    else:
        gate=load_json(ROOT/"results/v4_base_gate.json")
        assert gate["passed"]
        eligible=gate["eligible"]
        for label,opt in formal_plan().items():
            assert (ROOT/"results/v4/base"/label/str(opt["seed"])/"1000_flat.json").is_file()
        sets=[(g if g=="BASE" else f"{g}_{i}",i) for i in eligible for g in load_json(SPEC)["groups"]]
        if a.scenario=="rough":
            index=int(__import__("os").environ["SLURM_ARRAY_TASK_ID"])
            label,seed=sets[index]
            call("tools.v4_eval","--cohort","formal","--label",label,"--seed",seed,"--scenario","rough")
            return
    if a.limit:
        sets=sets[:a.limit]
    if not sets:
        print("No pending runs under the frozen V4 stage",a.action)
        return
    if a.action=="test":
        jobs=[(f"{g}-{s}","tools.v4_eval",["--cohort","formal","--label",g,"--seed",str(s),"--extras",
                                           *(["--trace"] if g in ("BASE",f"B1_{s}",f"B2_{s}") and s==sets[0][1] else [])]) for g,s in sets]
    else:
        jobs=[(f"{g}-{s}","tools.v4_formal",[a.action,"--label",g,"--seed",str(s)]) for g,s in sets]
    run_grid(f"V4-formal-{a.action}-{a.batch}",jobs,slots=a.slots)


if __name__=="__main__":
    main()

"""Schedule native Go1 workloads using the retained four-GPU Slurm allocation."""
import argparse
import os
import subprocess
import sys

from go1study.project import ROOT, load_json, write_json
from tools.v2_grid import run_grid


def module(name,*args):
    subprocess.run([sys.executable,"-m",name,*map(str,args)],check=True)


def train(cohort,label,seed):
    if cohort=="base":
        folder=ROOT/"logs/base"/str(seed)
        try:
            module("go1study.training","--phase","base","--group","BASE","--seed",seed,"--v6")
        except subprocess.CalledProcessError:
            if not (folder/"numerical_anomaly.json").is_file():
                raise
            return
    else:
        folder=ROOT/"logs/diagnostic"/label/str(seed)
        try:
            module("go1study.rootcause_updates","--label",label,"--v4-plan",f"v6_{cohort}_plan.json")
        except subprocess.CalledProcessError as error:
            numerical=(folder/"numerical_anomaly.json").exists()
            write_json(folder/"v6_status.json",{"status":"numerical_training_failure" if numerical else "runtime_error",
                                               "return_code":error.returncode})
            if not numerical or cohort=="smoke":
                raise
            return
        numeric=(folder/"numerical_anomaly.json").exists()
        write_json(folder/"v6_status.json",{"status":"completed_with_numerical_alert" if numeric else "completed"})
    if cohort in ("base","dev"):
        module("tools.v6_eval","--cohort",cohort,"--label",label,"--seed",seed)


def roster():
    rows=load_json(ROOT/"results/v6_formal_terminal.json")["records"]
    return [(row["label"],row["seed"]) for row in rows if row["evaluable"]]


def jobs(phase):
    if phase=="base":
        pairs=[("BASE",seed) for seed in load_json(ROOT/"results/v6_seed_lock.json")["used"]]
    else:
        pairs=[(label,item["seed"]) for label,item in load_json(ROOT/"configs"/f"v6_{phase}_plan.json")["runs"].items()]
    out=[]
    for label,seed in pairs:
        base=ROOT/"logs"
        folder=(base/"base" if phase=="base" else base/"diagnostic"/label)/str(seed)
        status=folder/"v6_status.json"
        if status.exists() and load_json(status)["status"]=="numerical_training_failure":
            continue
        if phase=="formal" and (folder/"receipt.json").exists() and status.exists():
            continue
        if phase in ("base","dev") and (ROOT/"results/v6"/phase/label/str(seed)/
                                         ("0850_flat.json" if phase=="base" else "1000_flat.json")).exists():
            continue
        out.append((f"{label}-{seed}","tools.v6_jobs",[f"worker-{phase}","--label",label,"--seed",str(seed)]))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    stages=("smoke","dev","base","formal")
    p.add_argument("phase",choices=("probe-smoke","test","rough",*stages,*(f"worker-{x}" for x in stages)))
    p.add_argument("--label")
    p.add_argument("--seed",type=int)
    p.add_argument("--limit",type=int)
    p.add_argument("--batch",default="all")
    a=p.parse_args()
    if a.phase.startswith("worker-"):
        train(a.phase.removeprefix("worker-"),a.label,a.seed)
        return
    if a.phase=="probe-smoke":
        rows=[("probe-9021","tools.v6_probe",["--seed","9021","--smoke"])]
    elif a.phase=="rough":
        label,seed=roster()[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        module("tools.v6_eval","--cohort","formal","--label",label,"--seed",seed,"--scenario","rough")
        return
    elif a.phase=="test":
        plans=roster()
        sample=next((s for l,s in plans if l==f"D2_{s}" and (f"B1_{s}",s) in plans),None)
        rows=[(f"{l}-{s}","tools.v6_eval",["--cohort","formal","--label",l,"--seed",str(s),"--extras",
                  *(["--trace"] if s==sample and l in ("BASE",f"D2_{s}",f"B1_{s}") else [])]) for l,s in plans]
    else:
        rows=jobs(a.phase)
    if a.limit:
        rows=rows[:a.limit]
    if rows:
        slots=1 if a.phase in ("probe-smoke","smoke") else 2
        run_grid(f"V6-{a.phase}-{a.batch}",rows,slots=slots)


if __name__=="__main__":
    main()

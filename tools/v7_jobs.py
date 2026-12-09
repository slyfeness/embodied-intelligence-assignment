"""Dispatch isolated V7 workers on the retained four-card assignment."""
import argparse
import subprocess
import sys

from go1study.project import ROOT, load_json
from tools.v2_grid import run_grid
from tools.v7_replay import SEEDS, freeze


def call(name,*args):
    subprocess.run([sys.executable,"-m",name,*map(str,args)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("replay","qualification","shared-probes","train","smoke-train","worker-shared","worker"))
    p.add_argument("--label")
    p.add_argument("--seed",type=int)
    p.add_argument("--plan",default="v7_train_plan.json")
    a=p.parse_args()
    if a.phase=="replay":
        freeze()
        run_grid("V7_replay_smoke",[("smoke","tools.v7_replay",["smoke","--seed","11011"])],1)
        rows=[(str(seed),"tools.v7_replay",["replay","--seed",str(seed)]) for seed in SEEDS]
        run_grid("V7_replay",rows,1)
    elif a.phase=="qualification":
        call("tools.v7_control","freeze")
        rows=[(str(seed),"tools.v7_replay",["qualify","--seed",str(seed)]) for seed in (9021,9022,*SEEDS)]
        run_grid("V7_qualification",rows,1)
        call("tools.v7_control","select")
    elif a.phase=="shared-probes":
        plan=load_json(ROOT/"configs/v7_controls.json")
        rows=[(str(s),"tools.v7_jobs",["worker-shared","--seed",str(s)]) for s in plan["seeds"]]
        run_grid("V7_shared_probes",rows,1)
    elif a.phase=="worker-shared":
        call("tools.v7_control","probe","--seed",a.seed)
        call("tools.v7_replay","baseline","--seed",a.seed)
    elif a.phase=="smoke-train":
        first=11066
        run_grid("V7_probe_smoke",[(str(first),"tools.v7_control",["probe","--seed",str(first),"--smoke"])],1)
        call("tools.v7_control","plan","--smoke")
        smoke="v7_smoke_plan.json"
        runs=load_json(ROOT/"configs"/smoke)["runs"]
        run_grid("V7_train_smoke",[(x,"tools.v7_jobs",["worker","--label",x,"--plan",smoke]) for x in runs],1)
    elif a.phase=="train":
        call("tools.v7_regression")
        plan=load_json(ROOT/"configs"/a.plan)
        rows=[(name,"tools.v7_jobs",["worker","--label",name,"--plan",a.plan]) for name in plan["runs"]]
        run_grid("V7_"+a.plan.removesuffix(".json"),rows,1)
    else:
        plan=load_json(ROOT/"configs"/a.plan)
        item=plan["runs"][a.label]
        call("go1study.rootcause_updates","--label",a.label,"--v4-plan",a.plan)
        if item["smoke"]:
            return
        for update in plan["checks"]:
            call("tools.v7_replay","control","--label",a.label,"--seed",item["seed"],"--update",update)


if __name__=="__main__":
    main()

"""Run each seed's two learning rates in separate processes on the same GPU."""
import argparse
import subprocess
import sys

from go1study.project import ROOT,load_json
from tools.v2_grid import run_grid


def paired(seed):
    conditions=load_json(ROOT/"configs/rootcause_controls.json")["runs"]
    labels=[f"C0_{seed}",f"C1_{seed}"]
    high,low=(conditions[x] for x in labels)
    assert {k:v for k,v in high.items() if k!="learning_rate"}=={k:v for k,v in low.items() if k!="learning_rate"}
    assert high["updates"]==low["updates"]==25
    for label in labels:
        subprocess.run([sys.executable,"-m","go1study.rootcause_updates","--label",label],check=True)
    for label in labels:
        subprocess.run([sys.executable,"-m","tools.v3_eval","--cohort","diagnostic","--group",label,
                        "--seed",str(seed),"--updates","0","1","5","10","25"],check=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed:
        paired(a.seed)
    else:
        run_grid("V3-root-lr-live",[(str(s),"tools.rootcause_live_pair",["--seed",str(s)]) for s in (404,606)],1)


if __name__=="__main__":
    main()

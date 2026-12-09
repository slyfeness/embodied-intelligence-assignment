"""Run only the explicitly selected first-stage jobs on the resident allocation."""
import argparse
import json
from pathlib import Path

from tools.phase import dispatch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("m2","m3","native-smoke","native-dev","development-eval","native-formal","formal-eval"))
    a=p.parse_args()
    base=Path("stage1/data")
    old=Path("/file_storage01/home/weiyu/lanyi/projects/go1_grid_curriculum")
    config=json.loads(Path("stage1/configs/protocol.json").read_text())["official_baseline"]
    if a.phase=="m2":
        jobs=[(key,"stage1.diagnose",[old/f"logs/formal/{key}/update_1000.pt",base/"m2"/key,"--suite","m2"])
              for key in ("B_101","B_202","F_202")]
    elif a.phase=="m3":
        jobs=[("frozen_interface","stage1.interface",[old,base/"m3"]),
              *[(key,"stage1.diagnose",[old/f"logs/formal/{key}/update_1000.pt",base/"stochastic"/key,"--suite","stochastic"])
                for key in ("B_202","F_202")]]
    elif a.phase in ("native-smoke","native-dev","native-formal"):
        profile={"native-smoke":"smoke","native-dev":"dev","native-formal":"formal"}[a.phase]
        seeds=config["acceptance_seeds"] if profile=="formal" else [config["development_seed"]]
        jobs=[(f"official_{seed}","stage1.native",[str(seed),profile]) for seed in seeds]
    else:
        profile="formal" if a.phase=="formal-eval" else "dev"
        seeds=config["acceptance_seeds"] if profile=="formal" else [config["development_seed"]]
        updates=[1000] if profile=="formal" else config["checkpoints"]
        request="acceptance" if profile=="formal" else "development"
        jobs=[(f"native_{seed}_{n}","stage1.diagnose",
               [base/"native"/profile/str(seed)/f"update_{n:04d}.pt",base/"native_eval"/profile/f"{seed}_{n}",
                "--suite",request]) for seed in seeds for n in updates]
    if a.phase=="formal-eval":
        jobs.append(("stock_playcheck_9001","stage1.native_playcheck",[]))
    dispatch("stage1-"+a.phase,jobs)


if __name__=="__main__":
    main()

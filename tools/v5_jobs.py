"""Launch V5 model jobs using the existing resident Slurm allocation."""
import argparse

from go1study.project import ROOT, load_json
from tools.v2_grid import run_grid


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("calibration",))
    parser.add_argument("--skip-smoke",action="store_true")
    options=parser.parse_args()
    seeds=load_json(ROOT/"configs/v5.json")["development_seeds"]
    if options.action=="calibration":
        jobs=[(f"{seed}-{policy}","tools.v5_calibrate",["--seed",str(seed),"--policy",policy])
              for seed in seeds for policy in ("stochastic","mean")]
        if not options.skip_smoke:
            name,module,args=jobs[0]
            run_grid("V5-calibration-smoke",[(name,module,args+["--smoke"])],slots=1)
        run_grid("V5-calibration",jobs,slots=1)


if __name__=="__main__":
    main()

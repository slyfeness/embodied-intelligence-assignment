"""Two matched historical-window branches using existing V2 weights and Adam."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

from go1study.project import ROOT, digest, load_json
from tools.v2_grid import run_grid

PLAN=ROOT/"configs/rootcause_late_controls.json"


def exact_ledger_state(path: Path, checkpoint_updates: int, cadence: int):
    """Read the versioned course ledger and replay its last partial interval."""
    previous=checkpoint_updates-(checkpoint_updates%cadence)
    history={row["iteration"]:row for row in
             map(json.loads,(path/"course_updates.jsonl").read_text().splitlines())}
    decision=history[previous]["decision"]
    at_cut=history[checkpoint_updates]
    assert decision["current_version"]==at_cut["version"]
    if any(decision["acted"]):
        counts=[0,0,0]
        successes=[0,0,0]
    else:
        counts=decision["seen"]
        successes=decision["successes"]
    added=[0,0,0]
    with gzip.open(path/"episodes.jsonl.gz","rt") as stream:
        for episode in map(json.loads,stream):
            n=episode["iteration"]
            if n>checkpoint_updates:
                break
            if n>previous and episode["feedback_included"]:
                band=episode["speed_bin"]
                assert episode["active_version_at_completion"]==at_cut["version"]
                added[band]+=1
                successes[band]+=int(episode["course_success"])
    for band in range(3):
        assert added[band]==sum(history[n]["episode_counts_by_speed"]["feedback_included"][band]
                                for n in range(previous+1,checkpoint_updates+1))
        counts[band]+=added[band]
    return {"completed_updates":checkpoint_updates, "caps":at_cut["caps"], "version":at_cut["version"],
            "counts":counts,"successes":successes,"historical_window_end":checkpoint_updates+49,
            "course_ledger_sha256":digest(path/"course_updates.jsonl"),
            "episode_ledger_sha256":digest(path/"episodes.jsonl.gz")}


def paired(seed):
    plan=load_json(PLAN)
    labels=[f"L0_{seed}", f"L1_{seed}"]
    high,low=(plan["runs"][label] for label in labels)
    assert {k:v for k,v in high.items() if k!="learning_rate"} == {k:v for k,v in low.items() if k!="learning_rate"}
    for label in labels:
        subprocess.run([sys.executable,"-m","go1study.rootcause_updates","--label",label,"--late"],check=True)
    for label in labels:
        subprocess.run([sys.executable,"-m","tools.v3_eval","--cohort","diagnostic","--group",label,
                        "--seed",str(seed),"--updates",*map(str,plan["checks"])],check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.seed:
        paired(args.seed)
    else:
        run_grid("V3-root-late",[(str(seed),"tools.rootcause_late",["--seed",str(seed)]) for seed in (404,606)],1)


if __name__=="__main__":
    main()

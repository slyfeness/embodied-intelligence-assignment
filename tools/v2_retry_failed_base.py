"""Seal a failed full Stage 1 cohort before retrying the next common recipe."""
import argparse
import subprocess

from go1study.project import ROOT,digest,load_json,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("step")
    args=parser.parse_args()
    result=subprocess.run(["sacct","-n","-P","-j",args.step,"--format=State"],capture_output=True,text=True,check=True)
    assert result.stdout.splitlines()[0]=="FAILED"
    gate=load_json(ROOT/"results/base_gate.json")
    original=gate["variant"]
    order=("original","track2","track2_pose025","track2_pose025_signed","track2_base750","track2_base750_half_lr","track2_base850_half_lr")
    assert not gate["all_passed"] and len({r["seed"] for r in gate["rows"]})==5
    assert len(gate["rows"])==15 and all(len(v)==64 for v in gate["checkpoint_sha256"].values())
    if original==order[-1]:
        raise RuntimeError("Every planned single-factor recipe is exhausted")
    archived=ROOT/"results/failed_base_cohorts"/original
    weights=ROOT/"logs/failed_base_cohorts"/original
    archived.mkdir(parents=True,exist_ok=False)
    weights.mkdir(parents=True,exist_ok=False)
    freeze=ROOT/"configs/v2_training_frozen.json"
    fail_config=freeze.with_name(f"v2_training_frozen_{original}_not_qualified.json")
    sha=digest(freeze)
    freeze.rename(fail_config)
    (ROOT/"results/base_gate.json").rename(archived/"base_gate.json")
    (ROOT/"results/base").rename(archived/"eval")
    (ROOT/"logs/base").rename(weights/"models")
    for key in ("M2-stage1-formal","M2-stage1-gate"):
        (ROOT/"logs/queues"/key).rename(weights/key)
    nxt=order[order.index(original)+1]
    write_json(archived/"archive_receipt.json",{"original_recipe":original,"frozen_sha":sha,
        "failed_stage":args.step,"models_preserved":5,"failed_cells":[r for r in gate["rows"] if not r["passed"]],
        "next_development_recipe":nxt,"rule":"No individual seed is removed. The next recipe is selected in development before all five formal seeds are trained anew."})
    print(nxt,flush=True)


if __name__=="__main__":
    main()

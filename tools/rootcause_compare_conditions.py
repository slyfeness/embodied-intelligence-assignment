"""Verify the single-variable comparisons from the public provenance files."""
import argparse
from pathlib import Path

from go1study.project import load_json, write_json


def except_keys(data, *keys):
    return {key: value for key, value in data.items() if key not in keys}


def check(control_root, update_root):
    paired=[]
    for prefix in ("C","L"):
        for seed in (404,606):
            folders=[control_root/f"{prefix}{branch}_{seed}"/str(seed) for branch in (0,1)]
            base, low=(load_json(f/"control.json") for f in folders)
            for name in ("plan_sha256","source_sha256","initial_checkpoint"):
                assert base[name]==low[name], name
            a,b=(r["condition"] for r in (base,low))
            assert except_keys(a,"learning_rate")==except_keys(b,"learning_rate")
            assert (a["learning_rate"],b["learning_rate"])==(.0003,.00003)
            pre,post=(load_json(f/"configuration.json") for f in folders)
            assert pre==post
            if prefix=="L":
                h0,h1=(load_json(f/"historical_start.json") for f in folders)
                assert h0==h1 and h0["checkpoint_sha256"]==base["initial_checkpoint"]
            pair=[load_json(f/"receipt.json") for f in folders]
            assert all(r["completed_updates"]==a["updates"] for r in pair)
            assert (pair[0]["actual_learning_rate"],pair[1]["actual_learning_rate"])==(.0003,.00003)
            paired.append({"prefix":prefix,"seed":seed,"initial_checkpoint_sha256":base["initial_checkpoint"],
                           "algorithm_source_sha256":base["source_sha256"],
                           "recorded_git_versions":[base["code_version"],low["code_version"]],
                           "only_active_learning_rate_differs":True})
    frozen=[]
    for seed in (404,606,808):
        proof=load_json(update_root/str(seed)/"receipt.json")
        variants=proof["results"]
        original=variants["original"]
        assert original["optimizer_entries_before"]==0 and original["actual_lr_before"]==.0003
        for label,expected_diff in (("lower_lr",{"learning_rate"}),("resume_adam",set()),("adaptive_kl",{"schedule"})):
            v=variants[label]
            keys={k for k,var in v["effective_algorithm"].items() if var!=original["effective_algorithm"][k]}
            assert keys==expected_diff
            assert (v["optimizer_entries_before"]>0)==(label=="resume_adam")
            assert v["actual_lr_before"]==(.00003 if label=="lower_lr" else original["actual_lr_before"])
            frozen.append({"seed":seed,"variant":label,"effective_parameter_differences":sorted(keys),
                           "optimizer_loaded":label=="resume_adam","rollout_sha256":proof["rollout_sha256"]})
    return {"live_pairs":paired,"frozen_comparisons":frozen}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled",type=Path,required=True)
    parser.add_argument("--frozen-updates",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    receipt=check(args.controlled,args.frozen_updates)
    write_json(args.output,receipt)
    print("Verified paired configuration changes",len(receipt["live_pairs"]),len(receipt["frozen_comparisons"]))


if __name__=="__main__":
    main()

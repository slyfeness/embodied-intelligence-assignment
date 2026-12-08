"""Check actual V4 fork weights, command range, effective options and course logs."""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from eval.model import load_actor,policy_input
from go1study.project import ROOT,digest,load_json,write_json
from tools.v4_eval import freeze_source,SPEC
from tools.v4_protocol import optimizer_receipt


def complete_runs():
    results=[]
    by_source=defaultdict(list)
    spec=load_json(SPEC)
    for directory in sorted((ROOT/"logs/diagnostic").glob("*/*")):
        if not (directory/"receipt.json").is_file():
            continue
        r=load_json(directory/"receipt.json")
        c=load_json(directory/"effective_configuration.json")
        assert r["condition"]==c["condition"] and c["full_stage2_command_range"]
        lr=r["condition"]["learning_rate"]
        epochs=r["condition"]["epochs"]
        assert c["rsl_rl"]["algorithm"]["num_learning_epochs"]==epochs
        optimizer_receipt(lr,c["optimizer_param_groups_lr"],r["actual_learning_rate"])
        for checkpoint in spec["checkpoints"]:
            p=directory/f"update_{checkpoint:04d}.pt"
            assert digest(p)==r["checkpoint_hashes"][str(checkpoint)]
        old=directory/"update_0000.pt"
        with np.load(directory/"probe_observations.npz",allow_pickle=False) as sample:
            obs=sample["state"].copy()
        command=obs[:,45]
        assert np.min(command)>=.29999 and np.max(command)<=1.50001
        assert all(np.any((command>=lo)&(command<hi)) for lo,hi in c["cpu_and_sim_settings"]["command"]["bins"])
        policy=load_actor(old,device="cpu")
        by_source[c["source_model_sha256"]].append((directory.parts[-2],policy,obs))
        force=r["actual_force"]
        if not c["condition"]["may_push"]:
            assert force=={"active_samples":0,"max_abs_force_N":0.0}
        label,seed=directory.parts[-2:]
        with (directory/"course_updates.jsonl").open() as f:
            course=[json.loads(row) for row in f]
        assert len(course)==spec["stage2_updates"]+1
        group=c["condition"]["group"]
        for i,row in enumerate(course):
            assert row["iteration"]==i
            if group=="B0":
                assert row["caps"]==[3.,3.,3.] and row["version"]==0
            elif group=="B1":
                assert len(set(row["caps"]))==1
            if i:
                change=row["version"]-course[i-1]["version"]
                assert change in (0,1)
                if change:
                    assert i%25==0 and min(row["decision"]["seen"])>=32
        with (directory/"ppo_updates.jsonl").open() as f:
            finite=[r["update"] for r in map(json.loads,f) if not r["finite_update"]]
        split_updates=sum(len(set(row["caps"]))>1 for row in course[1:])
        results.append({"label":label,"nonfinite_updates":finite,"seed":int(seed),"command_min":float(command.min()),"command_max":float(command.max()),
                        "source_sha256":c["source_model_sha256"],"effective_lr":lr,"epochs":epochs,"checkpoints":len(r["checked"]),
                        "actual_force":force,"decisions":course[-1]["version"],
                        "final_caps":course[-1]["caps"],"split_cap_updates":split_updates,"beyond_common_cap":bool(split_updates)})
    equality=[]
    for source,arms in by_source.items():
        first,ref,probe=arms[0]
        with torch.inference_mode():
            consistent=ref.act_inference(policy_input(torch.from_numpy(probe)))
            for lab,policy,_ in arms:
                assert all(torch.equal(a,b) for a,b in zip(ref.state_dict().values(),policy.state_dict().values()))
                actual=policy.act_inference(policy_input(torch.from_numpy(probe)))
                assert torch.equal(actual,consistent)
        equality.append({"source_sha256":source,"branches":[a[0] for a in arms],"same_weights_norms_and_outputs":True})
    return {"runs":results,"common_probe_output_equality":equality,"evaluation_manifests":
            {cohort:digest(freeze_source(cohort)) for cohort in ("dev","base","formal")}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result=complete_runs()
    assert result["runs"]
    write_json(ROOT/"results/v4_run_verification.json",result)
    print("Verified",len(result["runs"]),"complete continuation runs and",
          len(result["common_probe_output_equality"]),"same-weight fork groups",flush=True)


if __name__=="__main__":
    main()

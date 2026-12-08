"""Evaluate predeclared qualification gates from complete V4 evidence."""
import argparse
import json
from statistics import mean,median

from go1study.project import ROOT, digest, load_json, write_json
from tools.v3_stats import calculate, evaluate_csv
from tools.v4_eval import freeze_source,SPEC
from tools.v4_protocol import dev_verdict


def evaluated(cohort,label,seed,step,normal,*, namespace="v4", frozen_cases=None):
    path=freeze_source(cohort) if frozen_cases is None else frozen_cases
    manifest=load_json(path)["flat"]["cases"]
    if normal:
        manifest=[x for x in manifest if x["a"]==0]
    target=ROOT/"results"/namespace/cohort/label/str(seed)/f"{step:04d}_flat.csv"
    receipt=load_json(target.with_suffix(".json"))
    assert receipt["rows_sha256"]==digest(target)
    if label=="BASE":
        run=ROOT/"logs/base"/str(seed)
        checkpoint=run/"final.pt"
        expected=load_json(run/"receipt.json")["checkpoint_sha256"]
    else:
        run=ROOT/"logs/diagnostic"/label/str(seed)
        checkpoint=run/f"update_{step:04d}.pt"
        expected=load_json(run/"receipt.json")["checkpoint_hashes"][str(step)]
    assert receipt["checkpoint_sha256"]==expected==digest(checkpoint)
    cells=evaluate_csv(target,manifest,digest(path))
    return calculate(cells,load_json(SPEC)["motion_gate"]),cells


def complete_dev(plan_name):
    config=load_json(SPEC)
    plan=load_json(ROOT/"configs"/plan_name)
    outcomes=[]
    for label,item in plan["runs"].items():
        seed=item["seed"]
        folder=ROOT/"logs/diagnostic"/label/str(seed)
        receipt=load_json(folder/"receipt.json")
        params=load_json(folder/"effective_configuration.json")
        assert params["condition"]==item and receipt["condition"]==item
        assert receipt["completed_updates"]==config["stage2_updates"] and receipt["checked"]==config["checkpoints"]
        with (folder/"ppo_updates.jsonl").open() as f:
            trained=[json.loads(line) for line in f]
        assert [row["update"] for row in trained]==list(range(1,config["stage2_updates"]+1))
        learned=trained[-1]["parameters_l2_delta"]>0 and max(x["gradient_preclip_max"] or 0 for x in trained)>0
        finite=all(row["finite_update"] for row in trained)
        recorded_force=sum(row["actual_force"]["active_samples"] for row in trained)
        assert recorded_force==receipt["actual_force"]["active_samples"]
        assert bool(recorded_force)==bool(item["may_push"])
        rows=[]
        for step in config["checkpoints"]:
            metrics,cells=evaluated("dev",label,seed,step,step not in config["dev_force_checkpoints"])
            rows.append({"update":step,**metrics,"cells":cells})
        result=dev_verdict(rows,config["dev_max_recovery_auc_drop"],learns=learned,numerical=finite)
        per_update=[x["timing"]["rollout_seconds"]+x["timing"]["learning_seconds"] for x in trained[5:]]
        outcomes.append({"label":label,"seed":seed,"with_push":item["may_push"],"checks":rows,
                         "verified_actual_force":receipt["actual_force"],"condition":item,"wall_seconds":receipt["wall_seconds"],
                         "steady_update_seconds_median":median(per_update),**result})
    assert len(outcomes)==4
    dev_cohort=freeze_source("dev")
    intended=load_json(dev_cohort)["flat"]["cases"]
    unforced=[r for r in outcomes if not r["with_push"]]
    calibration=[]
    for seed in sorted({r["seed"] for r in unforced}):
        record=next(r for r in unforced if r["seed"]==seed)
        label=record["label"]
        for amp in config["primary_amplitudes"]:
            cells=[c for c in record["checks"][0]["cells"] if c["a"]==amp]
            assert sum(c["episodes"] for c in cells)==60 and len(cells)==3
            calibration.append({"seed":seed,"amplitude":amp,"planned":60,
                "recovery_and_survival_by_speed":[c["recovery_and_survival"] for c in cells],
                "mean_force_N":mean(c["peak_force_N"] for c in cells),
                "mean_abs_impulse_Ns":mean(c["mean_abs_impulse_y_Ns"] for c in cells)})
    first=unforced[0]
    directory=ROOT/"results/v4/dev"/first["label"]/str(first["seed"])
    from tools.v2_stats import load_csv
    original=load_csv(directory/"0000_flat.csv")
    rerun=directory/"repeated_b/0000_flat.csv"
    sensitivity=None
    if rerun.exists():
        duplicate=load_csv(rerun)
        assert len(original)==len(duplicate)==len(intended)
        assert all(a["episode"]==b["episode"] for a,b in zip(original,duplicate))
        sensitivity={"matched_cases":len(original),
            "success_flag_disagreement":sum(a["success"]!=b["success"] for a,b in zip(original,duplicate)),
            "survival_flag_disagreement":sum(a["survived"]!=b["survived"] for a,b in zip(original,duplicate)),
            "repeat_source":str(rerun.relative_to(ROOT))}
    answer={"passed":all(x["passed"] for x in outcomes),"learning_rate":outcomes[0]["condition"]["learning_rate"],
            "epochs":outcomes[0]["condition"]["epochs"],"plan_sha256":digest(ROOT/"configs"/plan_name),
            "runs":outcomes,"strong_calibration":calibration,"warp_same_conditions_repeat":sensitivity,"method":"All four paired long runs must qualify under the same optimizer and fixed thresholds."}
    write_json(ROOT/"results"/f"{plan_name.removesuffix('.json')}_gate.json",answer)
    if answer["passed"]:
        path=ROOT/"results/v4_stable.json"
        if path.exists():
            assert load_json(path)==answer
        else:
            write_json(path,answer)
    for row in outcomes:
        print(row["label"],row["passed"],"final/sustained",row["final_motion_pass"],row["sustained_failure"],
              "auc delta",row["recovery_auc_delta"],"finite",row["numerical"],"wall",row["wall_seconds"],flush=True)


def formal_seed_lock():
    search=load_json(ROOT/"results/input_qualification.json")["formal_seed_artifact_search"]
    assert all(not paths for paths in search.values()), search
    candidates=load_json(SPEC)["candidate_formal_seeds"]
    target=ROOT/"results/v4_seed_lock.json"
    selected={"used":candidates,"previous_output_files":search,"spec_sha256":digest(SPEC),
              "selection_rule":"Frozen five planned seeds, no matching previous evaluated, trained or selected artifacts found in V1–V3 run trees."}
    if target.exists():
        assert selected==load_json(target)
    else:
        write_json(target,selected)
    return candidates


def base_gate():
    assert load_json(ROOT/"results/v4_stable.json")["passed"]
    seeds=formal_seed_lock()
    plan=load_json(SPEC)
    qualified=[]
    samples=[]
    hashes={}
    for seed in seeds:
        metrics,cells=evaluated("base","BASE",seed,plan["base_updates"],True)
        source=ROOT/"logs/base"/str(seed)
        p=source/"final.pt"
        h=digest(p)
        training=load_json(source/"receipt.json")
        budget=load_json(source/"effective_configuration.json")["budget"]
        assert training["checkpoint_sha256"]==h
        assert budget["updates"]==plan["base_updates"] and budget["environments"]==plan["environments"]
        assert budget["steps_per_update"]==plan["steps_per_update"]
        hashes[str(seed)]=h
        if metrics["motion_pass"]:
            qualified.append(seed)
        samples.append({"seed":seed,"evaluated_checkpoint_sha256":h,**metrics,"cells":cells})
    receipt={"eligible":qualified,"checkpoint_sha256":hashes,"rows":samples,"all_seeds":seeds,
             "passed":len(qualified)>=plan["minimum_eligible_seeds"]}
    write_json(ROOT/"results/v4_base_gate.json",receipt)
    print("V4 base gate",qualified,"of",seeds,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("develop","seeds","base"))
    p.add_argument("--plan",default="v4_dev_lr30.json")
    args=p.parse_args()
    if args.action=="develop":
        complete_dev(args.plan)
    elif args.action=="seeds":
        formal_seed_lock()
    else:
        base_gate()


if __name__=="__main__":
    main()

"""Seal V5 stage gates from actual episode, course, optimizer, and checkpoint evidence."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
import math
import os

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import dump
from tools.v3_stats import retreat
from tools.v4_eval import SPEC as V4
from tools.v4_gates import evaluated
from tools.v5_eval import V5,case_path
from tools.v5_protocol import sampling_update,split_updates

GROUPS=("BASE","C0","B0","B1","B2")
LOCK=ROOT/"configs/v5_course_locked.json"


def qualified_plan(cohort):
    course=load_json(LOCK)
    assert course["passed"]
    spec=load_json(V5)
    old=load_json(V4)
    stable=ROOT/"source/v4/results/v4_stable.json"
    assert load_json(stable)["passed"]
    if cohort=="dev":
        seeds=spec["development_seeds"]
        arms=GROUPS[2:]
    else:
        mechanism=load_json(ROOT/"results/v5_mechanism_gate.json")
        assert mechanism["passed"]
        base=load_json(ROOT/"results/v5_base_gate.json")
        assert base["passed"]
        seeds=base["eligible"]
        arms=GROUPS[1:]
    runs={f"{arm}_{seed}":{"seed":seed,"group":"B1" if arm=="C0" else arm,
            "may_push":arm!="C0","updates":old["stage2_updates"],"learning_rate":old["default_learning_rate"],
            "epochs":old["default_epochs"]} for seed in seeds for arm in arms}
    data={"study_version":"v5","cohort":cohort,"checks":old["checkpoints"],"course_sha256":digest(LOCK),
          "v4_stable_sha256":digest(stable),"runs":runs}
    target=ROOT/"configs"/f"v5_{cohort}_plan.json"
    if target.exists():
        assert load_json(target)==data
    else:
        write_json(target,data)
    return data


def assessment(cohort,label,seed,n,normal):
    return evaluated(cohort,label,seed,n,normal,namespace="v5",frozen_cases=case_path(cohort))


def get_course(arm,seed):
    path=ROOT/"logs/diagnostic"/f"{arm}_{seed}"/str(seed)/"course_updates.jsonl"
    with path.open() as f:
        return [json.loads(line) for line in f]


def exposure(label,seed,frozen,public_path,actual_schedule,other_schedule=None,splits=None):
    path=ROOT/"logs/diagnostic"/label/str(seed)/"episodes.jsonl.gz"
    checkpoints=defaultdict(lambda:dict(episodes=0,planned=0,exposed=0,early_failures=0,
                                        recovered=0,success=0,actual_amplitude_sum=0.,
                                        peak_N_sum=0.,abs_impulse_Ns_sum=0.,strong_exposed=0))
    cross=[0,0,0]
    public_path.parent.mkdir(parents=True,exist_ok=True)
    fields=("env","control_step","iteration","steps","speed_bin","amplitude","planned_push","experienced_force",
            "failed_before_push","recovered","course_success","peak_abs_force_N","actual_impulse_Ns",
            "cap_at_episode_start","episode_version")
    with gzip.open(path,"rt") as stream, gzip.open(public_path,"wt",compresslevel=5,newline="") as public:
        out=csv.DictWriter(public,fieldnames=fields,extrasaction="ignore")
        out.writeheader()
        for row in map(json.loads,stream):
            out.writerow(row)
            band,amp=int(row["speed_bin"]),float(row["amplitude"])
            planned,exposed=row["planned_push"],row["experienced_force"]
            impulse=abs(row["actual_impulse_Ns"])
            peak=row["peak_abs_force_N"]
            assert (not exposed) or (planned and peak>0 and impulse>0)
            assert not row["course_success"] or row["recovered"] and row["survived"]
            index=math.floor((amp+1e-7)/frozen["dose_bin_width"]) if planned else -1
            peak_index=int(peak//50) if exposed else -1
            state=checkpoints[band,index,peak_index]
            for k,v in (("episodes",1),("planned",planned),("exposed",exposed),
                        ("early_failures",row["failed_before_push"]),("recovered",row["recovered"]),
                        ("success",row["course_success"]),("actual_amplitude_sum",amp if exposed else 0),
                        ("peak_N_sum",peak),("abs_impulse_Ns_sum",impulse),("strong_exposed",exposed and amp>=4.5)):
                state[k]+=v
            sample=sampling_update(row["control_step"],row["steps"],24)
            sampled=actual_schedule[sample]
            assert row["episode_version"]==sampled["version"],(label,band,row["control_step"],sample)
            assert abs(sampled["caps"][band]-row["cap_at_episode_start"])<2e-6
            if other_schedule is not None and exposed and splits[sample]:
                if amp>float(other_schedule[sample]["caps"][band])+2e-6:
                    cross[band]+=1
    out=[{"label":label,"seed":seed,"band":band,"a_bin":index,"peak_N_bin_50":peak_bin,**row}
         for (band,index,peak_bin),row in sorted(checkpoints.items())]
    return out,cross


def mechanics(cohort):
    plan=qualified_plan(cohort)
    spec=load_json(V5)
    old=load_json(V4)
    keys=plan["runs"]
    stage=ROOT/"results"/f"v5_{cohort}"
    stage.mkdir(exist_ok=True)
    conditions=[]
    dose=[]
    course_records=[]
    gates=[]
    for label,item in keys.items():
        seed=item["seed"]
        group=label.split("_",1)[0]
        folder=ROOT/"logs/diagnostic"/label/str(seed)
        receipt_path=folder/"receipt.json"
        if not receipt_path.is_file():
            mark=folder/"numerical_anomaly.json"
            if mark.is_file():
                gates.append({"label":label,"seed":seed,"final_pass":False,"sustained_failure":True,
                              "finite":False,"complete":False})
                continue
            raise RuntimeError(f"Missing training receipt for {label}")
        receipt=load_json(receipt_path)
        params=load_json(folder/"effective_configuration.json")
        assert receipt["condition"]==params["condition"]==item
        assert receipt["checked"]==old["checkpoints"] and receipt["completed_updates"]==old["stage2_updates"]
        assert params["optimizer_param_groups_lr"]==[item["learning_rate"]]
        with (folder/"ppo_updates.jsonl").open() as f:
            update=[json.loads(line) for line in f]
        assert [r["update"] for r in update]==list(range(1,old["stage2_updates"]+1))
        assert bool(receipt["actual_force"]["active_samples"])==item["may_push"]
        finite=all(r["finite_update"] for r in update)
        checks=[]
        if cohort=="dev":
            for n in old["checkpoints"]:
                cell,_=assessment("dev",label,seed,n,n not in old["dev_force_checkpoints"])
                checks.append({"update":n,**cell})
            conditions.extend({"label":label,"seed":seed,**r} for r in checks)
            end=checks[-1]
            eval_finite=all(load_json(ROOT/"results/v5/dev"/label/str(seed)/f"{n:04d}_flat.json"
                                         ).get("nonfinite_evaluation_episodes",0)==0 for n in old["checkpoints"])
            gates.append({"label":label,"seed":seed,"final_pass":end["motion_pass"],"finite":finite and eval_finite,
                          "eval_finite":eval_finite,
                          "sustained_failure":retreat(checks)["first_sustained_failure_update"] is not None,"complete":True,
                          "initial_recovery_auc":checks[0]["recovery_auc"],"final_recovery_auc":end["recovery_auc"]})
        actual=get_course(group,seed)
        assert [x["iteration"] for x in actual]==list(range(old["stage2_updates"]+1))
        schedule=load_json(LOCK)["frozen_course"]
        split=split_updates([r["caps"] for r in actual],schedule["increment"])
        if group=="B1":
            assert not any(split)
        if group=="B0":
            assert all(all(abs(v-schedule["maximum"])<2e-6 for v in x["caps"]) for x in actual)
        key=f"{'B1' if group=='B2' else 'B2'}_{seed}"
        other=get_course(key.split("_")[0],seed) if group in ("B1","B2") and key in keys and (
            ROOT/"logs/diagnostic"/key/str(seed)/"receipt.json").exists() else None
        split_b2=split if group=="B2" else (split_updates([r["caps"] for r in other],schedule["increment"]) if other else None)
        items,cross=exposure(label,seed,spec["mechanism_gate"],stage/"episode_exposure"/f"{label}.csv.gz",
                             actual,other,split_b2)
        dose.extend(items)
        qualified=[d for r in actual if (d:=r.get("decision")) and min(d["seen"])>=schedule["min_episodes"]]
        threshold=schedule["raise_threshold"]
        frontier_checks={"qualified":len(qualified),
                         "all_bands_ge_raise":sum(min(d["rates"])>=threshold for d in qualified),
                         "straddled_raise":sum(min(d["rates"])<threshold<=max(d["rates"]) for d in qualified),
                         "any_band_lt_drop":sum(min(d["rates"])<schedule["lower_threshold"] for d in qualified),
                         "min_band_rate":min((min(d["rates"]) for d in qualified),default=None),
                         "max_sampled_previous_cap":max((max(d["previous"]) for d in qualified),default=None)}
        course_records.append({"label":label,"seed":seed,"group":group,
                               "split_updates":sum(split[:-1]),"split_fraction":sum(split[:-1])/old["stage2_updates"],
                               "maximum_spread":max(max(x["caps"])-min(x["caps"]) for x in actual),
                               "different_from_other_by_band":[sum(abs(x["caps"][i]-y["caps"][i])>=schedule["increment"]-2e-6
                                    for x,y in zip(actual[:-1],other[:-1],strict=True)) for i in range(3)] if other else None,
                               "actual_exposures_outside_pair_cap_by_band":cross,"frontier_checks":frontier_checks,"finite":finite})
    if conditions:
        dump(stage/"motion_and_recovery.csv",conditions)
    dump(stage/"training_exposure.csv",dose)
    write_json(stage/"course_comparison.json",course_records)
    if cohort=="dev":
        activated=[]
        peers={r["label"]:r for r in course_records}
        for row in course_records:
            if row["group"]=="B2" and row["split_updates"]>=spec["mechanism_gate"]["min_split_updates"]:
                other=peers.get(f"B1_{row['seed']}")
                if other and (sum(row["actual_exposures_outside_pair_cap_by_band"])+sum(other["actual_exposures_outside_pair_cap_by_band"]))>0:
                    activated.append(row["seed"])
        stable=all(r["complete"] and r["finite"] and r["final_pass"] and not r["sustained_failure"] for r in gates)
        result={"passed":stable and bool(activated),"stability_passed":stable,
                "activation_seeds":activated,"runs":gates,"course_comparison":course_records,
                "dose_requirement":"At the sampled episode's native start step during a B2 split, a real exposed dose must exceed the paired arm's start-time same-band cap. Recorded episode versions and caps are verified against the pre-decision schedule."}
        write_json(ROOT/"results/v5_mechanism_gate.json",result)
        print("V5 mechanism gates",result["passed"],"stability",stable,"activated",activated,flush=True)


def seed_lock():
    spec=load_json(V5)
    historical=[ROOT.parent,*[p for p in ROOT.parent.iterdir() if p.is_dir() and p.name.startswith(("v2-","v3-","v4-"))]]
    seen=defaultdict(set)
    for project in historical:
        for name in ("logs","results"):
            folder=project/name
            if not folder.is_dir():
                continue
            for parent,dirs,files in os.walk(folder,followlinks=False):
                for token in os.path.relpath(parent,project).split(os.sep):
                    if token.isdigit() and 100<=int(token)<30000:
                        seen[int(token)].add(os.path.relpath(parent,ROOT.parent).split(os.sep)[0])
                if "configuration.json" in files:
                    doc=load_json(os.path.join(parent,"configuration.json"))
                    for token in ("seed","runtime_seed","seed_runtime"):
                        value=doc.get(token,doc.get("args",{}).get(token))
                        if isinstance(value,int):
                            seen[value].add(project.name)
    proposed=spec["candidate_formal_seeds"]
    offset=load_json(ROOT/"configs/v2.json")["stage2_rng_offset"]
    used=[]
    collisions={}
    alt=10003
    for n in proposed:
        overlap=seen.get(n,set())|seen.get(n+offset,set())
        if overlap:
            collisions[str(n)]=sorted(overlap)
            while alt in set(proposed)|set(used) or alt in seen or alt+offset in seen:
                alt+=1
            n=alt
        used.append(n)
    data={"used":used,"runtime_seed_map":{str(n):n+offset for n in used},
          "candidate_conflicts":collisions,"searched_projects":[x.name for x in historical],
          "spec_sha256":digest(V5)}
    write_json(ROOT/"results/v5_seed_lock.json",data)
    print("Seed lock",data,flush=True)


def base_gate():
    assert load_json(ROOT/"results/v5_mechanism_gate.json")["passed"]
    candidates=load_json(ROOT/"results/v5_seed_lock.json")["used"]
    spec=load_json(V5)
    n=load_json(V4)["base_updates"]
    rows=[]
    hashes={}
    for seed in candidates:
        directory=ROOT/"logs/base"/str(seed)
        if not (directory/"final.pt").is_file() and (directory/"numerical_anomaly.json").is_file():
            rows.append({"seed":seed,"motion_pass":False,"status":"numerical_training_failure",
                         "evidence":str((directory/"numerical_anomaly.json").relative_to(ROOT))})
            continue
        values,cells=assessment("base","BASE",seed,n,True)
        h=digest(directory/"final.pt")
        assert load_json(directory/"receipt.json")["checkpoint_sha256"]==h
        budget=load_json(directory/"effective_configuration.json")["budget"]
        assert (budget["environments"],budget["updates"],budget["steps_per_update"])==(4096,850,24)
        hashes[str(seed)]=h
        rows.append({"seed":seed,**values,"cells":cells,"checkpoint_sha256":h})
    eligible=[x["seed"] for x in rows if x["motion_pass"]]
    result={"eligible":eligible,"all_seeds":candidates,"rows":rows,"checkpoint_sha256":hashes,
            "passed":len(eligible)>=spec["min_formal_seeds"]}
    write_json(ROOT/"results/v5_base_gate.json",result)
    print("V5 base gate",eligible,"out of",candidates,flush=True)


def terminal():
    plan=qualified_plan("formal")
    base=load_json(ROOT/"results/v5_base_gate.json")
    rows=[{"label":"BASE","seed":s,"group":"BASE","status":"completed","evaluable":True} for s in base["eligible"]]
    for label,item in plan["runs"].items():
        seed=item["seed"]
        source=ROOT/"logs/diagnostic"/label/str(seed)
        trained=(source/"receipt.json").is_file()
        numerical=(source/"numerical_anomaly.json").is_file()
        if not trained and not numerical:
            raise RuntimeError(f"Unresolved technical failure {label}")
        rows.append({"label":label,"seed":seed,"group":label.split("_")[0],"evaluable":trained,
                     "status":"completed_with_numerical_alert" if trained and numerical else
                              "completed" if trained else "numerical_training_failure"})
    write_json(ROOT/"results/v5_formal_terminal.json",{"records":rows,"planned_models":len(rows),
                  "evaluable_models":sum(x["evaluable"] for x in rows)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seeds","dev-plan","formal-plan","dev-gate","base-gate","terminal","formal-dose"))
    a=p.parse_args()
    if a.action=="seeds":
        seed_lock()
    elif a.action.endswith("-plan"):
        qualified_plan(a.action.split("-")[0])
    elif a.action=="dev-gate":
        mechanics("dev")
    elif a.action=="base-gate":
        base_gate()
    elif a.action=="terminal":
        terminal()
    else:
        mechanics("formal")


if __name__=="__main__":
    main()

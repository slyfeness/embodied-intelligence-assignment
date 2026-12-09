"""Freeze V6 cohorts, controls and matched-seed routing."""
import argparse
from collections import defaultdict
import os

from go1study.project import ROOT,digest,load_json,write_json
from tools.v6_eval import SPEC,case_path,freeze
from tools.v4_gates import evaluated


def arms(cohort):
    groups=["B1","D0","D1","D2"] if cohort=="dev" else ["B0","B1","D0","D1","D2"]
    if load_json(ROOT/"results/feedback_audit/audit_gate.json")["b1p_required"]:
        groups += ["B1-P"]
    return groups


def lock_seeds():
    spec=load_json(SPEC)
    seen=defaultdict(set)
    history=[ROOT.parent,*sorted(d for d in ROOT.parent.iterdir() if d.is_dir() and d.name.startswith(("v2-","v3-","v4-","v5-")))]
    for old in history:
        for name in ("logs","results"):
            if not (old/name).is_dir():
                continue
            for directory,_,files in os.walk(old/name,followlinks=False):
                for token in os.path.relpath(directory,old).split(os.sep):
                    if token.isdigit():
                        seen[int(token)].add(old.name)
                if "configuration.json" in files:
                    conf=load_json(os.path.join(directory,"configuration.json"))
                    for k in ("seed","runtime_seed","seed_runtime"):
                        v=conf.get(k,conf.get("args",{}).get(k))
                        if isinstance(v,int):
                            seen[v].add(old.name)
    offset=load_json(ROOT/"configs/v2.json")["stage2_rng_offset"]
    candidates=spec["formal_seed_candidates"]
    use=[]
    conflicts={}
    alternative=11077
    for seed in candidates:
        if seen[seed] or seen[seed+offset] or seed+offset in candidates:
            conflicts[str(seed)]=sorted(seen[seed]|seen[seed+offset])
            while alternative in candidates or alternative in use or seen[alternative] or seen[alternative+offset]:
                alternative+=1
            seed=alternative
        use.append(seed)
    result={"used":use,"runtime_seed_map":{str(s):s+offset for s in use},
            "candidate_conflicts":conflicts,"searched_projects":[p.name for p in history],"spec_sha256":digest(SPEC)}
    write_json(ROOT/"results/v6_seed_lock.json",result)


def plan(cohort):
    spec=load_json(SPEC)
    if cohort=="smoke":
        locations=[("D2","D2SMOKE",9021),("B1-P","B1PSMOKE",9022)]
        full={"steps":3,"checkpoints":[0,1,2,3]}
    else:
        seeds=spec["dev_seeds"] if cohort=="dev" else load_json(ROOT/"results/v6_base_gate.json")["eligible"]
        locations=[(arm,f"{arm}_{s}",s) for s in seeds for arm in arms(cohort)]
        full={"steps":1000,"checkpoints":spec["checkpoints"]}
    runs={}
    for arm,label,seed in locations:
        runs[label]={"seed":seed,"group":arm,"may_push":True,"updates":full["steps"],"learning_rate":0.00003,"epochs":5}
        if cohort=="smoke":
            runs[label] |= {"smoke":True,"environments":128}
    if cohort=="formal":
        assert load_json(ROOT/"results/v6_mechanism_gate.json")["passed"]
        assert load_json(ROOT/"results/v6_base_gate.json")["passed"]
    result={"study_version":"v6","cohort":cohort,"checks":full["checkpoints"],"runs":runs,
            "course_sha256":digest(ROOT/"configs/v5_course_locked.json"),"v6_spec_sha256":digest(SPEC),
            "feedback_audit_sha256":digest(ROOT/"results/feedback_audit/audit_gate.json")}
    path=ROOT/"configs"/f"v6_{cohort}_plan.json"
    if path.exists():
        assert load_json(path)==result
    else:
        write_json(path,result)
    return result


def base_gate():
    seed_lock=load_json(ROOT/"results/v6_seed_lock.json")
    results=[]
    hashes={}
    for seed in seed_lock["used"]:
        folder=ROOT/"logs/base"/str(seed)
        if not (folder/"receipt.json").exists():
            assert (folder/"numerical_anomaly.json").exists()
            results.append({"seed":seed,"motion_pass":False,"status":"numerical_training_failure"})
            continue
        receipt=load_json(folder/"receipt.json")
        evidence,_=evaluated("base","BASE",seed,850,True,namespace="v6",frozen_cases=case_path("base"))
        budget=load_json(folder/"effective_configuration.json")["budget"]
        assert (budget["environments"],budget["updates"],budget["steps_per_update"])==(4096,850,24)
        hashes[str(seed)]=receipt["checkpoint_sha256"]
        results.append({"seed":seed,"motion_pass":evidence["motion_pass"],"motion":evidence,"checkpoint_sha256":hashes[str(seed)]})
    eligible=[row["seed"] for row in results if row["motion_pass"]]
    write_json(ROOT/"results/v6_base_gate.json",{"eligible":eligible,"all_seeds":seed_lock["used"],"rows":results,
              "checkpoint_sha256":hashes,"passed":len(eligible)>=load_json(SPEC)["activation"]["minimum_formal_seeds"]})


def terminal():
    base=load_json(ROOT/"results/v6_base_gate.json")
    rows=[{"label":"BASE","seed":s,"group":"BASE","status":"completed","evaluable":True} for s in base["eligible"]]
    for label,item in plan("formal")["runs"].items():
        seed=item["seed"]
        folder=ROOT/"logs/diagnostic"/label/str(seed)
        ready=(folder/"receipt.json").is_file()
        status=load_json(folder/"v6_status.json")["status"]
        rows.append({"label":label,"seed":seed,"group":item["group"],"status":status,"evaluable":ready})
    write_json(ROOT/"results/v6_formal_terminal.json",{"records":rows,"planned_models":len(rows),
              "evaluable_models":sum(r["evaluable"] for r in rows)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","base-gate","terminal"))
    a=p.parse_args()
    if a.action=="freeze":
        freeze()
        lock_seeds()
        plan("smoke")
        plan("dev")
    elif a.action=="base-gate":
        base_gate()
        if load_json(ROOT/"results/v6_base_gate.json")["passed"]:
            plan("formal")
    else:
        terminal()

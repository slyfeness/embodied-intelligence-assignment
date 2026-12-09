"""Admit formal V6 only after the observed development mechanism and stability pass."""
import argparse
import json

from go1study.project import ROOT, digest, load_json, write_json
from tools.v3_stats import retreat
from tools.v4_gates import evaluated
from tools.v6_eval import SPEC,case_path
from tools.v6_exposure import activation,exposure


def check_paired_probe_conditions(records, rounds):
    checked=0
    for seed in sorted({r["seed"] for r in records}):
        complete=[r for r in records if r["seed"]==seed and r["complete"]]
        for update in rounds:
            expected=None
            amplitude_reference=None
            for row in complete:
                doc=load_json(ROOT/"results/probes"/row["label"]/f"{update:04d}"/"cases.json")
                exact=("pair_id","slot","interval","band","command","start_step","duration_steps","direction")
                paired=(doc["seeds"],[{key:case[key] for key in exact} for case in doc["cases"]])
                if expected is None:
                    expected=paired
                else:
                    assert expected==paired,(seed,update,row["label"])
                    checked+=len(doc["cases"])
                if row["group"]!="B1-P":
                    amplitude=[case["amplitude"] for case in doc["cases"]]
                    if amplitude_reference is None:
                        amplitude_reference=amplitude
                    else:
                        assert amplitude==amplitude_reference,(seed,update,row["label"])
    return checked


def test_cohort():
    spec=load_json(SPEC)
    plan=load_json(ROOT/"configs/v6_dev_plan.json")
    output, behavior = [], []
    for label,item in plan["runs"].items():
        seed,arm=item["seed"],item["group"]
        run=ROOT/"logs/diagnostic"/label/str(seed)
        if not (run/"receipt.json").exists():
            row=load_json(run/"v6_status.json")
            output.append({"label":label,"seed":seed,"group":arm,
                           "complete":False,"final_motion_pass":False,"stable":False,"status":row})
            continue
        receipt=load_json(run/"receipt.json")
        params=load_json(run/"effective_configuration.json")
        assert receipt["checked"]==spec["checkpoints"] and receipt["completed_updates"]==1000
        assert receipt["condition"]==params["condition"]==item and receipt["environment_steps"]==98304000
        assert receipt["probe_rounds"]==len(spec["probe_rounds"])
        assert params["optimizer_param_groups_lr"]==[0.00003]
        policy_updates=[json.loads(r) for r in (run/"ppo_updates.jsonl").read_text().splitlines()]
        assert [u["update"] for u in policy_updates]==list(range(1,1001))
        fitness=[{"update":n,**evaluated("dev",label,seed,n,n not in spec["dev_force_checkpoints"],
                                       namespace="v6",frozen_cases=case_path("dev"))[0]} for n in spec["checkpoints"]]
        eval_flags=[load_json(ROOT/"results/v6/dev"/label/str(seed)/f"{n:04d}_flat.json")["nonfinite_evaluation_episodes"]
                    for n in spec["checkpoints"]]
        decisions=load_json(run/"sampling_decisions.json")
        for step,decision in zip(spec["probe_rounds"],decisions,strict=True):
            p=decision["probe"]
            checkpoint=ROOT/"../v2-20261207/logs/dev/track2_base850_half_lr"/str(seed)/"final.pt" if step==0 else run/f"update_{step:04d}.pt"
            probes=ROOT/"results/probes"/label/f"{step:04d}"
            assert p["planned_cases"]==576 and p["optimizer_steps"]==0 and p["isolation_verified"]
            assert p["training_snapshot_verified"] or step==0
            assert p["policy_sha256"]==digest(checkpoint) and p["episodes_sha256"]==digest(probes/"episodes.csv")
        exposure_stats=exposure(label,seed,"development")
        if arm=="D2":
            behavior.append(activation(label,seed,decisions,exposure_stats,spec["activation"]["minimum_tv"]))
        if arm in ("D0","D1"):
            assert all(r["applied_q"]==decisions[0]["applied_q"] for r in decisions)
        final=fitness[-1]
        sustained=retreat(fitness)["first_sustained_failure_update"] is not None
        finite=not any(eval_flags) and not receipt["probe_numerical_episodes"] and all(r["finite_update"] for r in policy_updates)
        output.append({"label":label,"seed":seed,"group":arm,"complete":True,
                       "final_motion_pass":final["motion_pass"],"finite":finite,"sustained":sustained,
                       "stable":final["motion_pass"] and finite and not sustained,"motion":fitness,"cost":receipt})
    treatment=[r for r in output if r["group"]=="D2"]
    stable=len(treatment)==2 and all(r["complete"] and r["stable"] for r in treatment)
    activated=any(a["threshold_rounds"]>=spec["activation"]["required_rounds"] and a["exposure_linked_rounds"]>0
                  for a in behavior)
    paired=check_paired_probe_conditions(output,spec["probe_rounds"])
    record={"passed":stable and activated,"stable":stable,"activated":activated,"mechanics":behavior,"records":output,
            "paired_native_probe_rows":paired}
    write_json(ROOT/"results/v6_mechanism_gate.json",record)
    print({k:record[k] for k in ("passed","stable","activated")},flush=True)
    for m in behavior:
        print(m["label"],m["threshold_rounds"],m["exposure_linked_rounds"],
              "max TV",max(r["q_tv"] for r in m["rounds"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("dev","formal"))
    a=p.parse_args()
    if a.cohort=="dev":
        test_cohort()
    else:
        retained=[]
        spec=load_json(SPEC)
        roster=load_json(ROOT/"results/v6_formal_terminal.json")["records"]
        checked=check_paired_probe_conditions(
            [r|{"complete":r["evaluable"]} for r in roster if r["group"]!="BASE"],spec["probe_rounds"])
        for row in roster:
            if row["evaluable"] and row["group"]!="BASE":
                label,seed=row["label"],row["seed"]
                summary=exposure(label,seed,"formal")
                if row["group"]=="D2":
                    history=load_json(ROOT/"logs/diagnostic"/label/str(seed)/"sampling_decisions.json")
                    retained.append(activation(label,seed,history,summary,spec["activation"]["minimum_tv"]))
        write_json(ROOT/"results/v6_formal_sampling_behavior.json",{"records":retained,"paired_native_probe_rows":checked})

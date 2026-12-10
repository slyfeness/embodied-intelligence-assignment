"""Frozen condition-by-condition evaluation and the M3 formal-run gate."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics as st

from brax_dr.train_native import FORMAL_PLAN_SHA, ROOT, load_json, digest
from brax_diagnostics.plan import write_json

PERCENTAGES=(25,50,75,100)
FIXED=Path("stage1/configs/formal_plan.json")
EXTENSION=ROOT/"configs"/"acceptance_extension.json"


def mean(rows,key):
    values = [float(row[key]) for row in rows if row[key]!=""]
    return st.mean(values) if values else None


def summarize(seed, base):
    source=base/f"seed_{seed}"
    plan=load_json(FIXED)
    assert digest(FIXED)==FORMAL_PLAN_SHA
    frozen=plan["gate"]
    rule=load_json(EXTENSION)["turn_and_combined_reasonable"]
    cases=plan["cases"]
    out=[]
    for label in PERCENTAGES:
        evaluation=source/"eval"/str(label)
        receipt=load_json(evaluation/"receipt.json")
        assert receipt["nominal_physics"] and receipt["episodes_sha256"]==digest(evaluation/"episodes.csv")
        assert receipt["plan_sha256"]==FORMAL_PLAN_SHA and receipt["seed"]==seed
        by_condition=defaultdict(list)
        with (evaluation/"episodes.csv").open() as fd:
            rows=list(csv.DictReader(fd))
        assert len(rows)==260 and len(cases)==260
        for row,case in zip(rows,cases,strict=True):
            key=(float(row["vx"]),float(row["yaw"]))
            assert (*key,int(row["seed"]))==(case["vx"],case["yaw"],case["seed"])
            by_condition[key].append(row)
        for (vx,yaw),group in by_condition.items():
            assert len(group)==20
            valid=len(group)
            success=[r for r in group if r["success"]=="True"]
            surv=sum(r["stop"]=="HORIZON" for r in group)
            numeric=sum(r["stop"]=="NUMERICAL" for r in group)
            d=mean(group,"displacement_initial_heading_m")
            actual_vx=mean(group,"forward_body_mean_ms")
            actual_yaw=mean(group,"yaw_mean_rad_s")
            err=mean(group,"rmse_v")
            feet=st.median(int(r["one_second_windows_with_two_feet_changing"]) for r in success) if success else 0
            category="straight" if yaw==0 else "turn" if vx==0 else "combined"
            if category=="straight":
                passed=(surv/valid>=frozen["straight_survival_min"] and len(success)/valid>=frozen["straight_joint_success_min"]
                        and err<=frozen["straight_mean_vx_rmse_max"] and numeric<=frozen["numerical_episodes_allowed"]
                        and actual_vx is not None and d is not None and actual_vx*vx>0 and d*vx>0 and feet>0)
            else:
                passed=(surv/valid>=rule["minimum_survival"] and len(success)/valid>=rule["minimum_tracking_success"]
                        and numeric<=rule["numerical_episodes_allowed"] and actual_yaw is not None and actual_yaw*yaw>0
                        and (vx==0 or (actual_vx is not None and actual_vx*vx>0)))
            out.append(dict(seed=seed,percent=label,vx=vx,yaw=yaw,motion=category,episodes=valid,success=len(success),
                survival=surv,numerical=numeric,vx_rmse=err,yaw_rmse=mean(group,"rmse_yaw"),
                actual_vx=actual_vx,actual_yaw=actual_yaw,delta_heading_m=d,roll_deg=mean(group,"roll_rmse_deg"),
                pitch_deg=mean(group,"pitch_rmse_deg"),contact_transitions_after_2s=mean(group,"foot_transitions_after_2s"),
                sustained_contact_seconds_median=feet,passed=bool(passed)))
    return out


def write_csv(path,rows):
    with path.open("w",newline="") as fd:
        writer=csv.DictWriter(fd,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development",action="store_true",required=True)
    a=parser.parse_args()
    base=ROOT/"data"
    rows=summarize(9001,base)
    write_csv(base/"DEVELOPMENT_CONDITIONS.csv",rows)
    final=[r for r in rows if r["percent"]==100]
    passed=all(r["passed"] for r in final)
    runtime=load_json(base/"seed_9001"/"runtime.json")
    evidence=load_json(base/"seed_9001"/"randomization_training.json")
    summary=dict(m3_status="PASS" if passed else "FAIL", formal_seeds=[101,202,303],
                 official_training_budget=load_json(base/"seed_9001"/"TRAINING_COMPLETE.json")["actual_env_steps"],
                 fixed_assay_sha256=FORMAL_PLAN_SHA,extension_sha256=digest(EXTENSION),
                 runtime=runtime,verified_randomization_samples=evidence["samples"],
                 failures=[r for r in final if not r["passed"]])
    write_json(base/"DEVELOPMENT_GATE.json",summary)
    if passed:
        write_json(base/"FROZEN_FORMAL.json",summary)
    print("M3_GATE",summary["m3_status"],"conditions",sum(r["passed"] for r in final),"/13",flush=True)


if __name__=="__main__":
    main()

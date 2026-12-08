"""Deterministic main metrics for V3, including paired per-checkpoint references."""
import argparse
from collections import defaultdict
from statistics import mean

import numpy as np

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import dump,interval,load_csv,metrics
from tools.v3_eval import SPEC,V2

OUT=ROOT/"results/summaries"


def evaluate_csv(path,expected_cases,expected_sha):
    evidence=load_json(path.with_suffix(".json"))
    assert evidence["manifest_sha256"]==expected_sha
    rows=load_csv(path)
    assert len(rows)==len(expected_cases)==evidence["rows"]
    by=defaultdict(list)
    for row,case in zip(rows,expected_cases):
        assert int(row["episode"])==case["episode"]
        assert float(row["push_amplitude_a"])==case["a"] and int(row["speed_bin"])==case["speed_bin"]
        assert row["pair_id"]==case["pair_id"]
        by[case["speed_bin"],case["a"]].append(row)
    records=[]
    for (band,a), episodes in sorted(by.items()):
        paired={r["pair_id"]:r for r in by[band,0]}
        records.append({"band":band,"a":a, **metrics(episodes,paired)})
    return records


def calculate(cells,gate):
    normal=[r for r in cells if r["a"]==0]
    perturbed=[r for r in cells if r["a"]>0]
    common={"normal_success":mean(r["task_success"] for r in normal),
            "normal_tracking":mean(r["tracking_score"] for r in normal),
            "normal_survival":mean(r["survival"] for r in normal),
            "normal_rmse":mean(r["rmse"] for r in normal),
            "motion_pass":all(r["survival"]>=gate["survival_min"]
                              and r["tracking_score"]>=gate["tracking_min"] and r["rmse"]<=gate["rmse_max"]
                              for r in normal),
            "failed_bands":[r["band"] for r in normal if r["survival"]<gate["survival_min"]
                            or r["tracking_score"]<gate["tracking_min"] or r["rmse"]>gate["rmse_max"]]}
    if not perturbed:
        return common
    by=defaultdict(list)
    for r in perturbed:
        by[r["band"]].append(r)
    auc=[]
    for rows in by.values():
        amplitudes=[r["a"] for r in rows]
        values=[r["recovery"] for r in rows]
        auc.append(float(np.trapezoid(values,amplitudes)/(amplitudes[-1]-amplitudes[0])))
    stable=sum(r["pre_stable_n"] for r in perturbed)
    count=sum(r["episodes"] for r in perturbed)
    return common|{"recovery":mean(r["recovery"] for r in perturbed),
                "recovery_auc":mean(auc),"worst_band_recovery":min(mean(r["recovery"] for r in rows) for rows in by.values()),
                "recovered_survived":mean(r["recovery_and_survival"] for r in perturbed),
                "pre_push_failure":sum(r["before_push_failures"] for r in perturbed)/count,
                "conditional_recovery":None if not stable else sum(r["pre_stable_n"]-r["prestable_not_recovered"] for r in perturbed)/stable,
                "conditional_denominator":stable,
                "paired_recovery_drop":mean(r["paired_virtual_drop"] for r in perturbed),
                "paired_task_drop":mean(r["paired_task_drop"] for r in perturbed),
                "paired_rmse_increase":mean(r["paired_rmse_increase"] for r in perturbed)}


def retreat(positive_rows):
    first_bad=next((r["update"] for r in positive_rows if not r["motion_pass"]),None)
    first_sustained=next((a["update"] for a,b in zip(positive_rows,positive_rows[1:]) if not a["motion_pass"] and not b["motion_pass"]),None)
    return {"first_failed_gate_update":first_bad,"first_sustained_failure_update":first_sustained}


def core(cohort, groups, seeds, selected_updates=None):
    cfg=load_json(SPEC)
    rows,all_cells,branch=[],[],[]
    assert cfg["sustained_rule"]["consecutive_failed_checkpoints"]==2
    manifest=ROOT/"configs"/f"eval_manifest_v3_{cohort}.json"
    cases=load_json(manifest)["flat"]["cases"]
    sig=digest(manifest)
    for seed in seeds:
        for group in groups:
            folder=ROOT/"results"/cohort/group/str(seed)
            count=selected_updates or (cfg["updates"] if cohort=="diagnostic" and group in cfg["conditions"] else (0,1000))
            assert count[0]==0 and count[-1]==1000
            summary=[]
            baseline=None
            for update in count:
                c=evaluate_csv(folder/f"{update}.csv",cases,sig)
                measures=calculate(c,cfg["motion_gate"])
                if baseline is None:
                    baseline=measures
                record={"group":group,"seed":seed,"update":update,**measures}
                for name in ("normal_success","normal_rmse","recovery","recovery_auc","recovered_survived"):
                    record[f"delta_{name}"]=record[name]-baseline[name]
                summary.append(record)
                rows.append(record)
                all_cells.extend({"group":group,"seed":seed,"update":update,**r} for r in c)
            end=summary[-1]
            sustained=retreat(summary[1:])
            branch.append({"group":group,"seed":seed,"initial_passed":baseline["motion_pass"],"final_passed":end["motion_pass"],
                           **sustained,"auc_gain":end["delta_recovery_auc"],
                           "recovered_survived_gain":end["delta_recovered_survived"],
                           "learning_gate":end["delta_recovery_auc"]>=cfg["learning_rule"]["min_recovery_auc_gain"] and
                               end["delta_recovered_survived"]>=cfg["learning_rule"]["min_recovery_and_survival_gain"]})
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/f"{cohort}_checkpoints.csv",rows)
    dump(OUT/f"{cohort}_cells.csv",all_cells)
    write_json(OUT/f"{cohort}_verdicts.json",branch)


def m1():
    cfg=load_json(SPEC)
    path=ROOT/"configs/eval_manifest_v2.json"
    sig=digest(path)
    cases=load_json(path)["flat"]["cases"]
    final_groups=("B0","B1","B2","B3")
    all_cells=[]
    rows=[]
    contrasts={}
    for seed in cfg["retrospective_seeds"]:
        for group in ("BASE",*final_groups):
            p=ROOT/"results/m1"/f"BASE_{seed}_flat.csv" if group=="BASE" else V2/"results/push"/f"{group}_{seed}_flat.csv"
            cells=evaluate_csv(p,cases,sig)
            record=calculate(cells,cfg["motion_gate"])
            if group=="BASE":
                base=record
            else:
                for name in ("normal_success","normal_rmse","recovery","recovery_auc","recovered_survived"):
                    contrasts.setdefault((group,name),[]).append(record[name]-base[name])
            rows.append({"group":group,"seed":seed,**record})
            all_cells.extend({"group":group,"seed":seed,**r} for r in cells)
    assert sum(r["episodes"] for r in all_cells if r["group"]=="BASE")==1500
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/"m1_cells.csv",all_cells)
    dump(OUT/"m1_models.csv",rows)
    dump(OUT/"m1_paired_stage2_minus_base.csv",[{"group":g,"metric":m,**interval(d)} for (g,m),d in contrasts.items()])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("m1","diagnostic","selection","holdout"))
    p.add_argument("--groups",nargs="+")
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--updates",nargs="+",type=int)
    a=p.parse_args()
    if a.cohort=="m1":
        m1()
    else:
        cfg=load_json(SPEC)
        core(a.cohort,a.groups or list(cfg["conditions"]),a.seeds or cfg["development_seeds"],a.updates)


if __name__=="__main__":
    main()

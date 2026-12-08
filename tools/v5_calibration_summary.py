"""Verify all paired calibration cells and freeze the course from development data."""
import argparse
from collections import defaultdict
import csv
import math
from statistics import mean

from go1study.project import ROOT, config, digest, load_json, write_json
from tools.v5_protocol import amplitudes

SPEC=ROOT/"configs/v5.json"


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    spread=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return max(0,center-spread),min(1,center+spread)


def verify_calibration(root,spec):
    cal=spec["calibration"]
    summaries=[]
    pair_file=None
    receipts=[]
    for seed in spec["development_seeds"]:
        for policy in ("stochastic","mean"):
            path=root/str(seed)/policy
            receipt=load_json(path/"receipt.json")
            assert receipt["optimizer_steps"]==0 and receipt["normalizers_and_full_state_unchanged"]
            assert receipt["spec_sha256"]==digest(SPEC)
            assert receipt["csv_sha256"]==digest(path/"episodes.csv")
            assert receipt["pair_cases_sha256"]==digest(path/"cases.json")
            cases=load_json(path/"cases.json")["cases"]
            if pair_file is None:
                pair_file=cases
            else:
                assert cases==pair_file
            grouped=defaultdict(list)
            with (path/"episodes.csv").open() as f:
                for row in csv.DictReader(f):
                    mode,level,band=row["mode"],float(row["level"]),int(row["band"])
                    index=int(row["pair_id"])
                    case=cases[index]
                    assert (seed,policy,band)==(int(row["seed"]),row["policy"],case["band"])
                    assert int(row["start_step"])==case["start_step"]
                    assert float(row["command_vx"])==case["command"][0]
                    want=float(amplitudes(mode,level,case["frontier_uniform"],.8))
                    assert abs(float(row["amplitude"])-want)<1e-6
                    assert (row["planned_push"]=="True")==(level>0)
                    if row["failed_before_push"]=="True":
                        assert row["course_success"]=="False"
                    assert (row["course_success"]=="True")==all(row[field]=="True" for field in ("recovered","survived"))
                    grouped[mode,level,band].append(row)
            assert set(grouped)=={(mode,amp,band) for mode in ("fixed","frontier") for amp in cal[mode] for band in range(3)}
            assert sum(map(len,grouped.values()))==receipt["rows"]
            receipts.append({"seed":seed,"policy":policy,**receipt})
            for (mode,level,band),rows in sorted(grouped.items()):
                n=len(rows)
                assert n==cal["per_band"] and len({x["pair_id"] for x in rows})==n
                key="course_success" if level else "survived"
                k=sum(x[key]=="True" for x in rows)
                good=[x for x in rows if x["actual_exposed"]=="True" and x["nonfinite_physics"]=="False"]
                low,high=wilson(k,n)
                summaries.append({"seed":seed,"policy":policy,"mode":mode,"level":level,"band":band,
                    "denominator":n,"successes":k,"rate":k/n,"low":low,"high":high,
                    "metric":key,"nonfinite":sum(x["nonfinite_physics"]=="True" for x in rows),
                    "pre_push_failure":sum(x["failed_before_push"]=="True" for x in rows),
                    "actual_exposed":len(good),"peak_N_mean":mean(float(x["peak_force_N"]) for x in good) if good else 0.,
                    "peak_N_max":max((float(x["peak_force_N"]) for x in good),default=0.),
                    "impulse_Ns_mean":mean(abs(float(x["impulse_Ns"])) for x in good) if good else 0.})
    return summaries,receipts


def freeze_course(rows,spec):
    cal=spec["calibration"]
    candidates=spec["candidate_course"]
    course=config()["course"] | load_json(ROOT/"configs/v2.json")["course"]
    hi=[]
    for level in sorted(cal["frontier"]):
        matching=[r for r in rows if r["level"]==level and r["level"]>=candidates["initial"]]
        if any(r["nonfinite"] for r in matching):
            break
        if matching and level<=candidates["maximum"]:
            hi.append(level)
    matches=[]
    threshold=course["raise_threshold"]
    for level in hi:
        for seed in spec["development_seeds"]:
            these=sorted([r for r in rows if r["mode"]=="frontier" and r["level"]==level and
                          r["seed"]==seed and r["policy"]=="stochastic"],key=lambda x:x["band"])
            rates=[r["rate"] for r in these]
            if min(rates)<threshold<=max(rates) and max(rates)-min(rates)>=cal["minimum_threshold_spread"]-1e-12:
                matches.append({"seed":seed,"upper_cap":level,"band_rates":rates,"b1_global_rate":mean(rates)})
    selected=(course|{"initial":candidates["initial"],"maximum":max(hi)}) if matches else None
    return {"passed":bool(matches),"frozen_course":selected,"threshold_crossings":matches,"safe_candidates":hi,
            "success_requirement":"At least one paired development seed crosses 80% across bands by at least six percentage points",
            "amplitude_ood":"No >6.0 amplitude selected. Uncalibrated doses outside verified support are not claimed.",
            "calibration_summary_sha256":digest(ROOT/"results/v5_calibration_cells.csv"),
            "config_sha256":digest(SPEC)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    spec=load_json(SPEC)
    rows,receipts=verify_calibration(ROOT/"results/calibration",spec)
    path=ROOT/"results/v5_calibration_cells.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    decision=freeze_course(rows,spec)
    target=ROOT/"configs/v5_course_locked.json"
    if target.exists():
        assert load_json(target)==decision
    else:
        write_json(target,decision)
    write_json(ROOT/"results/v5_calibration_verification.json",{"total":sum(x["rows"] for x in receipts),
               "n_cells":len(rows),"worker_receipts":receipts,"passed":decision["passed"]})
    print("V5 calibration",sum(x["rows"] for x in receipts),decision,flush=True)


if __name__=="__main__":
    main()

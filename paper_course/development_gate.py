"""Decide whether the preregistered full-budget G development run is usable."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import statistics as st

import numpy as np

from brax_diagnostics.plan import write_json
from paper_course.train import FROZEN, GROUPS, ROOT, read, sha


def main():
    data=ROOT/"data"
    main=data/"development"/"G_9001"
    run=read(main/"TRAINING_COMPLETE.json")
    receipt=read(data/"assays"/"G_9001_p100"/"receipt.json")
    exported=read(data/"exports"/"G_9001"/"verification.json")
    basis=read(Path("stage1/configs/formal_plan.json"))["gate"]
    trial=data/"assays"/"G_9001_p100"/"fundamental.csv"
    with trial.open() as fd:
        rows=list(csv.DictReader(fd))
    grouped=defaultdict(list)
    for r in rows:
        if float(r["vx"])!=0. and float(r["yaw"])==0.:
            grouped[float(r["vx"])].append(r)
    report=[]
    for speed,part in sorted(grouped.items()):
        valid=[r for r in part if r["heading_displacement"]]
        survived=sum(r["survived"]=="True" for r in part)
        successful=sum(r["success"]=="True" for r in part)
        vx=st.mean(float(r["vx_mean"]) for r in valid) if valid else 0.
        displacement=st.mean(float(r["heading_displacement"]) for r in valid) if valid else 0.
        foot=st.median(int(r["contacts_after_2s"]) for r in part)
        num=sum(r["stop"]=="NUMERICAL" for r in part)
        rmse=st.mean(float(r["rmse_v"]) for r in part)
        gate=(len(part)==20 and survived/20>=basis["straight_survival_min"] and
              successful/20>=basis["straight_joint_success_min"] and rmse<=basis["straight_mean_vx_rmse_max"]
              and vx*speed>0 and displacement*speed>0 and foot>0 and num==0)
        report.append(dict(speed=speed,survived=survived,successful=successful,mean_vx=vx,
                           projected_displacement=displacement,median_contact_transitions=foot,rmse=rmse,numerical=num,passed=gate))
    seeds=[read(data/"smoke"/f"{method}_9001"/"INITIAL_NETWORK.json")["tree_sha256"] for method in GROUPS]
    assert len(set(seeds))==1 and len(report)==6 and len(rows)==260
    assert receipt["weight_sha256"]==run["checkpoints"]["100"]==exported["native_sha256"]
    with np.load(main/"course"/f"step_{run['actual_environment_steps']:012d}.npz") as state:
        weight=state["weights"]
        exposure=state["exposure"]
        active=int(np.count_nonzero(weight))
        counts=state["counters"]
        assert np.isfinite(weight).all() and int(np.sum(exposure))==run["actual_environment_steps"]
        assert np.min(weight)>=0 and np.max(weight)<=1
    good=(all(r["passed"] for r in report) and active>16 and int(counts[4])>0 and
          exported["complete_replay"] and exported["max_abs_error"]<=exported["tolerance"])
    gate=dict(status="PASS" if good else "FAIL",protocol_sha256=sha(FROZEN),source_weight=receipt["weight_sha256"],
              final_expanded=receipt["results"]["expanded"],final_fundamental=receipt["results"]["fundamental"],
              six_band_gait=report,final_supported_cells=active,successful_joint_segments=int(counts[4]),
              shared_smoke_initial_weights=seeds[0],export=exported)
    write_json(data/"DEVELOPMENT_GATE.json",gate)
    print("DEVELOPMENT_GATE",gate["status"],"supported",active,flush=True)


if __name__=="__main__":
    main()

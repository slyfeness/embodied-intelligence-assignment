"""Independently replay the fixed-budget course ledger for each trained model."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from itertools import groupby
from math import isclose

from go1study.project import ROOT,config,digest,load_json,write_json


def audit(job):
    phase,group,seed=job
    settings=config()
    spec=load_json(ROOT/"configs/v2.json")
    course=settings["course"]|spec["course"]
    path=ROOT/"logs"/phase
    path=(path/group if phase=="push" else path)/str(seed)
    receipt=load_json(path/"receipt.json")
    assert receipt["checkpoint_sha256"]==digest(path/"final.pt")
    freeze=load_json(ROOT/"configs/v2_training_frozen.json")
    budget=freeze.get("base_budget",freeze["budget"]) if phase=="base" else freeze["budget"]
    assert receipt["environment_steps"]==budget["environments"]*budget["steps_per_update"]*budget["updates"]
    with (path/"course_updates.jsonl").open() as file:
        updates={item["iteration"]:item for item in map(json.loads,file)}
    assert sorted(updates)==list(range(budget["updates"]+1))
    version=0
    counts=[0]*3
    hits=[0]*3
    episodes=planned=early=recovered=exposed=frontier=older=success=updated=0
    prev=updates[0]["caps"]
    with gzip.open(path/"episodes.jsonl.gz","rt") as data:
        grouped=iter(groupby(map(json.loads,data),key=lambda r:r["iteration"]))
        segment=next(grouped,None)
        for iteration in range(1,budget["updates"]+1):
            if segment and segment[0]==iteration:
                for row in segment[1]:
                    episodes+=1
                    planned+=row["planned_push"]
                    early+=row["failed_before_push"]
                    recovered+=row["recovered"]
                    exposed+=row["experienced_force"]
                    success+=row["course_success"]
                    assert row["active_version_at_completion"]==version and row["episode_version"]<=version
                    assert row["course_success"]==bool(row["recovered"] and row["survived"])
                    band=row["speed_bin"]
                    assert 0<=row["amplitude"]<=row["cap_at_episode_start"]+1e-6
                    if not row["planned_push"]:
                        assert row["amplitude"]==0 and not row["force_N"]
                    if row["failed_before_push"]:
                        assert row["planned_push"] and not row["recovered"] and not row["experienced_force"]
                    force=row["force_N"]
                    assert len(force)<=row["duration_steps"]+1
                    assert isclose(sum(force)*.02,row["actual_impulse_Ns"],abs_tol=1e-6)
                    assert isclose(max((abs(x) for x in force),default=0.),row["peak_abs_force_N"],abs_tol=1e-8)
                    include=row["planned_push"] and row["episode_version"]==version and (
                        row["amplitude"]>=course["frontier_fraction"]*row["cap_at_episode_start"])
                    assert include==row["feedback_included"]
                    if include:
                        assert isclose(row["cap_at_episode_start"],prev[band],abs_tol=1e-6)
                        counts[band]+=1
                        hits[band]+=row["course_success"]
                        frontier+=1
                    older+=bool(row["planned_push"] and row["episode_version"]<version)
                segment=next(grouped,None)
            turn=updates[iteration]
            if iteration%course["cadence"]==0:
                d=turn["decision"]
                assert counts==d["seen"] and hits==d["successes"]
                gate=(phase=="push" and group!="B0" and min(counts)>=course["min_episodes"])
                assert d["acted"]==[gate]*3
                expected=prev
                if gate:
                    rates=[k/n for k,n in zip(hits,counts)]
                    used=[sum(rates)/3]*3 if group=="B1" else rates
                    inc=course["increment"]
                    step=[inc if r>=course["raise_threshold"] else -inc if r<course["lower_threshold"] else 0 for r in used]
                    expected=[max(course["minimum"],min(course["maximum"],c+x)) for c,x in zip(prev,step)]
                    version+=1
                    updated+=1
                    counts=[0]*3
                    hits=[0]*3
                assert all(isclose(a,b,abs_tol=1e-6) for a,b in zip(expected,turn["caps"]))
            else:
                assert turn["caps"]==prev and turn["decision"] is None
            assert turn["version"]==version
            prev=turn["caps"]
    assert segment is None
    assert episodes==receipt["completed_episodes"] and exposed==receipt["exposed_episodes"]
    if phase=="base":
        assert planned==0 and exposed==0 and updated==0
    if group=="B0" and phase=="push":
        assert prev==[3.0]*3
    return {"phase":phase,"group":group,"seed":seed,"episodes":episodes,"planned":planned,"exposed":exposed,
            "early_failures":early,"recovered":recovered,"recovered_and_survived":success,"frontier_accepted":frontier,
            "expired_planned_episodes":older,"version_updates":updated,"final_caps":prev,
            "environment_steps":receipt["environment_steps"]}


def main():
    spec=load_json(ROOT/"configs/v2.json")
    seeds=spec["formal_seeds"]
    jobs=[("base","BASE",s) for s in seeds]+[("push",g,s) for g in ("B0","B1","B2","B3") for s in seeds]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(audit,jobs))
    write_json(ROOT/"results/v2_training_audit.json",rows)
    print(f"Verified all {len(rows)} schedules and {sum(r['episodes'] for r in rows)} completed training episodes",flush=True)


if __name__=="__main__":
    main()

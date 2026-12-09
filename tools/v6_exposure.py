"""Audit real new-episode assignments, censoring, forces and consumed PPO steps."""
from collections import defaultdict
import csv
import gzip
import json
import math

from go1study.project import ROOT,load_json
from tools.v5_protocol import sampling_update


def kind(planned,a):
    if not planned:
        assert a==0.
        return -2
    assert 0<=a<=6.000002
    return min(int(a)-3,2) if a>=3. else -1


def exposure(label,seed,cohort):
    run=ROOT/"logs/diagnostic"/label/str(seed)
    receipt=load_json(run/"receipt.json")
    expected_steps=receipt["environment_steps"]
    timeline=[json.loads(r) for r in (run/"sampling_timeline.jsonl").read_text().splitlines()]
    assert [r["update"] for r in timeline]==list(range(receipt["completed_updates"]+1))
    target=ROOT/"results/training_exposure"/cohort
    target.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(lambda:dict(starts=0,completed=0,used_control_steps=0,
                                    exposed=0,early_failures=0,successes=0,
                                    total_peak_N=0.,total_abs_impulse_Ns=0.,strong_exposed=0))
    path=target/f"{label}.csv.gz"
    totals=load_json(run/"right_censored.json")
    control=totals["control_step"]
    endings=totals["fields"]
    final_age=endings["study_elapsed"]
    continuous=dict.fromkeys(range(len(final_age)),0)
    def put(row,completed):
        n,t,env=row["steps"],row["control_step"],row["env"]
        isvalid=(t-n==continuous[env])
        assert isvalid,(label,env,n,t,continuous[env])
        continuous[env]=t
        b=row["speed_bin"]
        sampled=timeline[sampling_update(t,n,24)]
        assert row["episode_version"]==sampled["version"],(label,env,t,n,row["episode_version"],sampled)
        a=row["amplitude"]
        assert math.isclose(row["cap_at_episode_start"],sampled["caps"][b],rel_tol=0,abs_tol=2e-6)
        planned=row["planned_push"]
        index=kind(planned,a)
        exposed=row["experienced_force"]
        peak,imp=row["peak_abs_force_N"],abs(row["actual_impulse_Ns"])
        assert not exposed or (planned and peak>0. and imp>0.)
        clocks=row["control_step"]-n
        block=sampled["update"]//100
        q=sampled["q"][index] if index>=0 and sampled["rho"] is not None else None
        g=groups[block,b,index]
        for key,value in (("starts",1),("completed",completed),("used_control_steps",n),("exposed",exposed),
                          ("early_failures",row["failed_before_push"]),("successes",row["course_success"]),
                          ("total_peak_N",peak),("total_abs_impulse_Ns",imp),("strong_exposed",exposed and a>=4.5)):
            g[key]+=value
        writer.writerow([env,clocks,t,n,b,index,a,q,sampled["rho"],sampled["version"],
                         row["cap_at_episode_start"],planned,exposed,peak,imp,row["failed_before_push"],
                         row["course_success"] if completed else "",completed])
    with gzip.open(run/"episodes.jsonl.gz","rt") as raw,gzip.open(path,"wt",compresslevel=4,newline="") as csv_file:
        writer=csv.writer(csv_file)
        writer.writerow(("env","start_control_step","end_or_censor_control_step","used_control_steps",
                         "speed_bin","interval","amplitude","challenge_q","rho","sampling_version","cap",
                         "planned_push","actual_exposed","peak_N","impulse_Ns","failed_before_push","course_success","completed"))
        for line in raw:
            put(json.loads(line),True)
        for i,n in enumerate(final_age):
            forces=totals["force_N"].get(str(i),[])
            put(dict(env=i, control_step=control, steps=n, speed_bin=endings["study_bin"][i],
                     cap_at_episode_start=endings["study_episode_cap"][i],
                     episode_version=endings["study_episode_version"][i],amplitude=endings["pert_mag"][i],
                     planned_push=endings["study_planned"][i],experienced_force=endings["study_exposed"][i],
                     peak_abs_force_N=max(map(abs,forces),default=0),
                     actual_impulse_Ns=.02*sum(forces),failed_before_push=False,course_success=False),False)
    assert sum(r["used_control_steps"] for r in groups.values())==expected_steps
    summary=[dict(cohort=cohort,label=label,seed=seed,block=block,speed_bin=b,interval=i,**result)
             for (block,b,i),result in sorted(groups.items())]
    with (target/f"{label}_bins.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return summary


def activation(label,seed,decisions,groups,threshold):
    def frequencies(block,key):
        values=[sum(r[key] for r in groups if r["block"]==block and r["interval"]==i) for i in range(3)]
        return [x/sum(values) for x in values] if sum(values) else [0.]*3
    def tv(a,b):
        return sum(abs(x-y) for x,y in zip(a,b,strict=True))/2
    base=decisions[0]["applied_q"]
    initial_realized=frequencies(0,"exposed")
    rows=[]
    for result in decisions:
        update=result["update"]
        q=result["applied_q"]
        shares=frequencies(update//100,"starts")
        real=frequencies(update//100,"exposed")
        strongest=max(range(3),key=lambda i:abs(q[i]-base[i]))
        sign=q[strongest]-base[strongest]
        changed=sign*(real[strongest]-initial_realized[strongest])>0
        confirms=tv(shares,q)<tv(shares,base) and changed
        rows.append({"update":update,"q":q,"q0":base,"start_share":shares,"applied_force_share":real,
                     "q_tv":tv(q,base),"start_tv_from_current_q":tv(shares,q),
                     "start_tv_from_q0":tv(shares,base),"exposure_moved_with_largest_q_change":changed,
                     "probability_and_realized_change":confirms and tv(q,base)>=threshold})
    return {"label":label,"seed":seed,"rounds":rows,
            "threshold_rounds":sum(r["q_tv"]>=threshold for r in rows),
            "exposure_linked_rounds":sum(r["probability_and_realized_change"] for r in rows)}

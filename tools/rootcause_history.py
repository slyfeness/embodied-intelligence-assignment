"""Reconstruct aligned V2 history from actual logs, events, and checkpoint state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean,median

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import dump,load_csv
from tools.v3_eval import V2,base_path

SPEC=ROOT/"configs/rootcause_probe.json"
OUT=ROOT/"results/historical_analysis"


def scalar_events(path):
    logs=EventAccumulator(str(path),size_guidance={"scalars":0})
    logs.Reload()
    tags=logs.Tags()["scalars"]
    return {key:{int(event.step)+1:event.value for event in logs.Scalars(key)}
            for key in tags if "noise" in key.lower() or "value" in key.lower() or "length" in key.lower()}


def one(job):
    group,seed=job
    root=V2/"logs/push"/group/str(seed)
    options=load_json(root/"configuration.json")
    init=load_json(root/"initialization.json")
    base=V2/"logs/base"/str(seed)
    origin=load_json(base/"configuration.json")
    names=("course_updates.jsonl","iteration_times.jsonl","episodes.jsonl.gz","configuration.json","initialization.json")
    shas={k:digest(root/k) for k in names}
    training={x["update"]:x for x in map(json.loads,(root/"iteration_times.jsonl").read_text().splitlines())}
    history={x["iteration"]:x for x in map(json.loads,(root/"course_updates.jsonl").read_text().splitlines())}
    scalars=scalar_events(root)
    episode_file=root/"episodes.jsonl.gz"
    work=np.zeros((1001,3,10),dtype=np.float64)
    lengths=[[] for _ in range(40)]
    with gzip.open(episode_file,"rt") as stream:
        for raw in stream:
            r=json.loads(raw)
            k,b=r["iteration"],r["speed_bin"]
            work[k,b]+=(1,r["steps"],r["tracking_over_horizon"],r["survived"],r["task_success"],r["planned_push"],
                        r["failed_before_push"],r["recovered"],r["experienced_force"],r["amplitude"])
            lengths[(k-1)//25].append(r["steps"])
    assert int(work[:,:,0].sum())==load_json(root/"receipt.json")["completed_episodes"]
    detail=[]; windows=[]
    for i in range(1,1001):
        counters=work[i].sum(0)
        n,step,track,survive,task,planned,early,recovered,exposed,amplitude=counters
        meta=history[i]
        noise=next((series.get(i) for tag,series in scalars.items() if "noise" in tag.lower()),None)
        detail.append({"group":group,"seed":seed,"update":i,"completed":int(n),
                       "mean_completed_episode_steps":step/n if n else None,"full_horizon_tracking":track/n if n else None,
                       "survival":survive/n if n else None,"task_success":task/n if n else None,
                       "planned":int(planned),"pre_push_failure":early/planned if planned else None,
                       "recovery":recovered/planned if planned else None,"mean_scheduled_amplitude":amplitude/planned if planned else None,
                       "value_loss":training[i]["value"],"policy_entropy":training[i]["entropy"],"mean_action_std":noise,
                       "caps":meta["caps"],"version":meta["version"]})
    for window in range(40):
        end=(window+1)*25
        selected=work[end-24:end+1].sum((0,1))
        n,steps,track,survive,task,planned,early,recovered,exp,amplitude=selected
        batch=detail[end-25:end]
        windows.append({"group":group,"seed":seed,"start":end-24,"end":end,"complete":int(n),
                        "mean_episode_steps":steps/n if n else None,"median_episode_steps":median(lengths[window]) if n else None,
                        "task_success":task/n if n else None,"tracking":track/n if n else None,"survival":survive/n if n else None,
                        "pre_push_failure":early/planned if planned else None,"planned":int(planned),"recovery":recovered/planned if planned else None,
                        "median_value_loss":median(r["value_loss"] for r in batch),"mean_policy_entropy":mean(r["policy_entropy"] for r in batch),
                        "mean_action_std":mean([r["mean_action_std"] for r in batch if r["mean_action_std"] is not None]) if any(r["mean_action_std"] is not None for r in batch) else None,
                        "caps":history[end]["caps"],"version":history[end]["version"]})
    # A completed 1000-step episode first fits in update 42 (24 steps per update).
    eligible=[r for r in windows if r["start"]>=51]
    abrupt=[]
    for old,new in zip(eligible,eligible[1:]):
        if (old["task_success"] is not None and new["task_success"] is not None and old["task_success"]-new["task_success"]>=.20) or (
            old["median_episode_steps"] is not None and new["median_episode_steps"] is not None
            and old["median_episode_steps"]>0 and new["median_episode_steps"]<old["median_episode_steps"]*.5):
            abrupt.append({"before":old,"after":new})
    return detail,windows,{"group":group,"seed":seed,"initial":init,"v2_log_directory":str(root),"hashes":shas,
                          "stage1_rsl":origin["rsl_rl"]["algorithm"],"stage2_rsl":options["rsl_rl"]["algorithm"],
                          "tensorboard_selected_tags":list(scalars),"abrupt_windows":abrupt}


def state_stats(seed):
    source=base_path(seed)
    model=torch.load(source,map_location="cpu",weights_only=False)
    state=model["model_state_dict"]
    first=next(k for k,v in state.items() if k.startswith("critic.") and v.ndim==2)
    norm={k:t.tolist() for k,t in state.items() if "obs_normalizer" in k}
    return {"seed":seed,"sha256":digest(source),"normalizers":norm,"force_indices":[119,120,121,122],
            "first_critic_layer":first,"critic_force_weights":state[first][:,119:123].tolist(),
            "action_std":state["std"].tolist(),"optimizer_parameter_entries":len(model["optimizer_state_dict"]["state"]),
            "checkpoint_keys":list(model)}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=load_json(SPEC)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(one,cfg["history_cases"]))
    details=[row for entry in results for row in entry[0]]
    windows=[row for entry in results for row in entry[1]]
    audit=[entry[2] for entry in results]
    dump(OUT/"per_update.csv",details)
    dump(OUT/"windows_25.csv",windows)
    write_json(OUT/"runs_and_change_windows.json",audit)
    write_json(OUT/"base_checkpoint_statistics.json",[state_stats(s) for s in cfg["evaluation_models"]])
    old=load_csv(V2/"results/efficiency/learning_curve.csv")
    dump(OUT/"historical_checkpoint_evaluation.csv", old)
    print(len(details),"history updates,",len(windows),"windows and",len(old),"fixed checkpoint evaluations",flush=True)


if __name__=="__main__":
    main()

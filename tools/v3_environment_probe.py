"""Compare frozen mean and sampled actions on the actual V2 training path."""
import argparse
import os
import time

import numpy as np
import torch
import warp

from eval.model import load_actor
from go1study.project import ROOT,config,digest,load_json,write_json
from go1study.training import registry
from go1study.v3_training import MeasuredBridge,MeasuredCourse,motion_rows
from tools.v2_grid import run_grid
from tools.v3_eval import SPEC,V2,base_path


def run(seed):
    p=ROOT/"results/training_environment_probe"/f"{seed}.json"
    if p.exists():
        return
    envs,steps=512,24
    spec=load_json(SPEC)
    frozen=load_json(V2/"configs/v2_training_frozen.json")
    v2=load_json(ROOT/"configs/v2.json")
    settings=config()
    settings["course"].update(v2["course"],maximum=0.0,push_episode_probability=0.0)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    model=base_path(seed)
    policy=load_actor(model)
    torch.set_num_threads(2)
    modes=[]
    for sampled in (False, True):
        raw=MeasuredCourse(settings,"B0",1000,steps,envs,"push",frozen["weights"])
        bridge=MeasuredBridge(raw,envs,seed+v2["stage2_rng_offset"],None,steps,device_rank=0,
                             randomization_fn=registry.get_domain_randomizer(settings["task"]))
        horizon=raw._config.episode_length
        initial=bridge.get_observations()
        obs=initial
        start=time.perf_counter()
        active=torch.ones(envs,device="cuda:0",dtype=torch.bool)
        seen=[]
        counts=[]
        torch.manual_seed(spec["action_evaluation_seed_offset"]+seed)
        with torch.inference_mode():
            for _ in range(horizon):
                action=policy.act(obs) if sampled else policy.act_inference(obs)
                obs, _, ended, _=bridge.step(action)
                packet,_=bridge.pending.pop()
                bridge.counts.clear()
                mask=ended.bool()&active
                seen.append(packet[mask])
                counts.append(torch.stack((active.sum()*12, ((action.abs()>1)&active[:,None]).sum())))
                active=active&~ended.bool()
        total, clipped=torch.stack(counts).sum(0).cpu().tolist()
        terminal=torch.cat(seen).cpu().numpy()
        assert len(terminal)==envs and not bool(active.any())
        modes.append({"mode":"sampled" if sampled else "deterministic","action_components":total,
                      "clipped_fraction":clipped/total,"bands":motion_rows(terminal,horizon,settings["evaluation"]["post_failure_speed_error"]),
                      "initial_command_min":float(initial["state"][:,45].min()),
                      "initial_command_max":float(initial["state"][:,45].max()),"wall_seconds":time.perf_counter()-start})
    write_json(p,{"seed":seed,"model_sha256":digest(model),"environments_per_mode":envs,"no_gradient_updates":True,"modes":modes})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed is None:
        seeds=load_json(SPEC)["development_seeds"]
        run_grid("V3-train-env-probe",[(str(s),"tools.v3_environment_probe",["--seed",str(s)]) for s in seeds],1)
    else:
        run(a.seed)


if __name__=="__main__":
    main()

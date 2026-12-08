"""Replay one native PPO update with four single-factor optimizer settings."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from eval.model import load_actor
from go1study.project import ROOT,digest,load_json,write_json
from go1study.v3_ppo_audit import PPOAudit,policy_on,gaussian_kl
from go1study.v3_training import finite_json
from tools.v2_grid import run_grid
from tools.v3_eval import base_path

CONFIG=ROOT/"configs/rootcause_first_update.json"


def install_rollout(fr,device):
    states={field:torch.as_tensor(fr[key],device=device) for field,key in
            (("state","raw_actor"),("privileged_state","raw_critic"))}
    steps,envs=states["state"].shape[:2]
    obs=TensorDict({name:data[0] for name,data in states.items()},batch_size=[envs],device=device)
    stock=RolloutStorage("rl",envs,steps,obs,[12],device)
    for field,values in states.items():
        stock.observations[field].copy_(values)
    for field,key in (("actions","action"),("mu","mu"),("sigma","std"),("actions_log_prob","old_logp"),
                      ("values","values"),("advantages","advantages"),("returns","returns"),("rewards","rewards"),("dones","dones")):
        getattr(stock,field).copy_(torch.as_tensor(fr[key],device=device))
    stock.step=steps
    return stock


def saved_norm(policy,fr,device):
    for role in ("actor","critic"):
        module=getattr(policy,role+"_obs_normalizer")
        for field,attr in (("mean","_mean"),("var","_var"),("std","_std"),("count","count")):
            getattr(module,attr).copy_(torch.as_tensor(fr[f"norm_end_{role}_{field}"],device=device))


def run(seed):
    input_dir=ROOT/"results/frozen_rollout"/str(seed)
    output=ROOT/"results/update_diagnostics"/str(seed)
    output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    plan=load_json(CONFIG)
    source=base_path(seed)
    capture=input_dir/"first_rollout_full.npz"
    origin=load_json(input_dir/"receipt.json")
    assert digest(capture)==origin["first_rollout_full_sha256"]
    frames=dict(np.load(capture))
    source_state=torch.load(source,map_location="cpu",weights_only=False)
    settings=load_json(input_dir/"configuration.json")["rsl_rl"]["algorithm"]
    settings={k:v for k,v in settings.items() if k!="class_name"}
    raw_probe=dict(np.load(input_dir/"probe_observations.npz"))
    device="cuda:0"
    probe=TensorDict({k:torch.as_tensor(v,device=device) for k,v in raw_probe.items()},
                     batch_size=[len(raw_probe["state"])],device=device)
    all_results={}
    for label,experiment in plan["variants"].items():
        policy=load_actor(source,device)
        policy.train()
        with torch.no_grad():
            saved_norm(policy,frames,device)
            before=policy_on(policy,probe)
        st=install_rollout(frames,device)
        kwargs=settings|{k:v for k,v in experiment.items() if k!="resume_adam"}
        alg=PPO(policy,st,device=device,**kwargs)
        if experiment.get("resume_adam"):
            alg.optimizer.load_state_dict(source_state["optimizer_state_dict"])
            for group in alg.optimizer.param_groups:
                group["lr"]=kwargs["learning_rate"]
        entries=len(alg.optimizer.state)
        pre_lr=float(alg.optimizer.param_groups[0]["lr"])
        assert pre_lr==kwargs["learning_rate"]
        audit=PPOAudit(alg,probe,bridge=None)
        torch.manual_seed(plan["minibatch_seed"])
        loss=audit.audit_update(alg.update)
        with torch.no_grad():
            after=policy_on(policy,probe)
            delta=(after[0]-before[0]).abs()
            action_probe={f"{phase}_{k}":t.cpu().numpy() for phase,res in (("before",before),("after",after))
                          for k,t in zip(("actor_mean","actor_std","critic_value"),res)}
        np.savez_compressed(output/f"{label}_probe.npz",**raw_probe,**action_probe)
        dest=output/f"{label}_update1.pt"
        torch.save({"model_state_dict":policy.state_dict(),"optimizer_state_dict":alg.optimizer.state_dict(),
                    "infos":{"completed_ppo_updates":1,"source_rollout":origin["first_rollout_full_sha256"]}},dest)
        record={"experiment":label,"seed":seed,"optimizer_entries_before":entries,"actual_lr_before":pre_lr,
                "effective_algorithm":kwargs,"loss":loss,"frozen_probe_actor_mean_delta_mean":delta.mean().item(),
                "frozen_probe_actor_mean_delta_max":delta.max().item(),"checkpoint_sha256":digest(dest),
                "fixed_observation_action_kl":gaussian_kl(*before[:2],*after[:2]).mean().item(),**audit.update_log}
        all_results[label]=finite_json(record)
        write_json(output/f"{label}.json",all_results[label])
        print(seed,label,record["fixed_observation_action_kl"],record["ppo_clip_fraction"],flush=True)
    write_json(output/"receipt.json",{"model_sha256":digest(source),"rollout_sha256":digest(capture),
               "settings_sha256":digest(CONFIG),"started_from_same_frozen_batch_for_all_controls":True,
               "wall_seconds":time.perf_counter()-start,"results":all_results})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    plan=load_json(CONFIG)
    if a.seed:
        run(a.seed)
    else:
        run_grid("V3-root-optimizer-replay",[(str(s),"tools.rootcause_first_step",["--seed",str(s)]) for s in plan["frozen_cases"]],1)


if __name__=="__main__":
    main()

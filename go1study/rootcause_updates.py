"""Run short, native-path PPO controls after an evidence-triggered decision."""
import argparse
import json
import subprocess
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np
import torch

from go1study.environment import PACKET_COLUMNS
from go1study.ledger import EpisodeLedger
from go1study.project import ROOT,config,digest,load_json,write_json
from go1study.rootcause_probe import CHANNELS,construct,norms
from go1study.scheduler import CapScheduler
from go1study.v3_ppo_audit import PPOAudit,policy_on
from go1study.v3_training import finite_json
from tools.v2_grid import run_grid
from tools.v3_eval import V2

PLAN=ROOT/"configs/rootcause_controls.json"


def mask_for(channels):
    def zero_selected(_,args):
        (x,)=args
        y=x.clone()
        y[...,list(channels)]=0
        return (y,)
    return zero_selected


def save_sample(path,storage,policy,count=48):
    selection=slice(0,count)
    items={k:storage.observations[k][:,selection].detach().cpu().numpy() for k in ("state","privileged_state")}
    for k in ("actions","mu","sigma","actions_log_prob","values","rewards","returns","advantages","dones"):
        items[k]=getattr(storage,k)[:,selection].detach().cpu().numpy()
    items.update({k:v.cpu().numpy() for k,v in norms(policy).items()})
    np.savez_compressed(path,**items)


def run(label, late=False):
    plan_path=ROOT/"configs/rootcause_late_controls.json" if late else PLAN
    plan=load_json(plan_path)
    item=plan["runs"][label]
    seed,updates=item["seed"],item["updates"]
    folder=ROOT/"logs/diagnostic"/label/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists():
        old=load_json(folder/"receipt.json")
        assert old["condition"]==item
        return
    if (folder/"configuration.json").exists():
        raise RuntimeError(f"Incomplete control {label}")
    begin=time.perf_counter()
    source=None
    course_start=None
    if late:
        from tools.rootcause_late import exact_ledger_state
        origin=V2/"logs/push"/item["group"]/str(seed)
        index=item["v2_checkpoint_index"]
        source=origin/f"model_{index}.pt"
        cadence=(config()["course"] | load_json(ROOT/"configs/v2.json")["course"])["cadence"]
        course_start=exact_ledger_state(origin,index+1,cadence)
        write_json(folder/"historical_start.json",course_start|{"original_checkpoint":str(source),"checkpoint_sha256":digest(source)})
    runner,env,fixed,initial_checkpoint=construct(seed,item["group"],folder,may_push=item.get("may_push",True),
                                                  source=source,course_start=course_start)
    if late:
        assert initial_checkpoint["iter"] == item["v2_checkpoint_index"]
        assert initial_checkpoint["optimizer_state_dict"]["state"]

    alg,bridge=runner.alg,runner.env
    control_file=folder/"control.json"
    code=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[1]),"rev-parse","HEAD"],text=True).strip()
    write_json(control_file,{"experiment":label, "condition":item,"plan_sha256":digest(plan_path),
                             "code_version":code,"source_sha256":digest(Path(__file__)),
                             "initial_checkpoint":load_json(folder/"initialization.json")["baseline_sha256"]})
    if "learning_rate" in item:
        alg.learning_rate=item["learning_rate"]
        for group in alg.optimizer.param_groups:
            group["lr"]=alg.learning_rate
    if item.get("resume_adam"):
        alg.optimizer.load_state_dict(initial_checkpoint["optimizer_state_dict"])
        for group in alg.optimizer.param_groups:
            group["lr"]=alg.learning_rate
    if item.get("adaptive_schedule"):
        alg.schedule="adaptive"
    if item.get("masked_critic_channels"):
        assert set(item["masked_critic_channels"])<=set(CHANNELS)
        alg.policy.critic.register_forward_pre_hook(mask_for(item["masked_critic_channels"]))
    monitor=PPOAudit(alg,fixed,bridge)
    scheduler=CapScheduler(env.course,env.study["groups"][item["group"]]["caps"])
    if course_start is not None:
        scheduler.caps[:]=course_start["caps"]
        scheduler.version=course_start["version"]
        scheduler.counts[:]=course_start["counts"]
        scheduler.successes[:]=course_start["successes"]
    start_index=course_start["completed_updates"] if course_start else 0
    ledger=EpisodeLedger(folder,scheduler,env._config.episode_length,env.dt)
    original_update=alg.update
    checks=[0,*sorted(set([n for n in (1,5,10,25,50,100) if n<=updates]+[updates]))]
    files={}
    proof={}
    with torch.no_grad():
        baseline_mean,_,_=policy_on(alg.policy,fixed)
    def save(n):
        name=folder/f"update_{n:04d}.pt"
        runner.save(str(name),infos={"completed_ppo_updates":n,"condition":item})
        files[str(n)]=digest(name)
    def update():
        n=monitor.updates+1
        if n in checks and n!=0:
            save_sample(folder/f"rollout_{n:04d}_sample.npz",alg.storage,alg.policy)
        return monitor.audit_update(original_update)
    alg.update=update
    original_log=runner.logger.log
    save(0)
    with (folder/"ppo_updates.jsonl").open("w",buffering=1) as stream:
        def log(**kw):
            n=kw["it"]+1
            packets,done=zip(*bridge.pending)
            rows=torch.stack(packets)
            shape=len(PACKET_COLUMNS)
            executed=torch.cat((rows[:,:,:shape],torch.stack(done).unsqueeze(-1),rows[:,:,-1:]),dim=-1).cpu().numpy()
            last=scheduler.version
            courses=ledger.consume(executed,start_index+n)
            if last!=scheduler.version:
                bridge.env_state.info["study_caps"]=jnp.broadcast_to(jnp.asarray(scheduler.caps),(bridge.num_envs,3))
                bridge.env_state.info["study_version"]=jnp.full((bridge.num_envs,),scheduler.version,jnp.int32)
            physical=bridge.finish_measurements(env._config.episode_length,env.study["evaluation"]["post_failure_speed_error"])
            with torch.no_grad():
                mu,std,value=policy_on(alg.policy,fixed)
                change=(mu-baseline_mean).abs()
            row={"update":n,"loss":kw["loss_dict"],"timing":{
                     "rollout_seconds":kw["collect_time"],"learning_seconds":kw["learn_time"]},
                 "motion":physical,"course":courses,"probe_actor_abs_delta_mean":change.mean().item(),
                 "probe_actor_abs_delta_max":change.max().item(),"probe_value_mean":value.mean().item(),**monitor.update_log}
            stream.write(json.dumps(finite_json(row),allow_nan=False,separators=(",",":"))+"\n")
            if n in checks:
                save(n)
                np.savez_compressed(folder/f"probe_{n:04d}.npz",actor_mean=mu.cpu().numpy(),actor_std=std.cpu().numpy(),
                                    critic=value.cpu().numpy(),**{k:v.cpu().numpy() for k,v in fixed.items()})
            proof["completed"]=n
            original_log(**kw)
        runner.logger.log=log
        try:
            runner.learn(num_learning_iterations=updates,init_at_random_ep_len=False)
        finally:
            ledger.close()
    assert proof["completed"]==updates and set(files)==set(map(str,checks))
    write_json(folder/"ppo_correctness.json",{"first_rollout":monitor.first_rollout,"actual_timeout":monitor.timeout_proof})
    write_json(folder/"receipt.json",{"condition":item,"checked":checks,"completed_updates":updates,
                "checkpoint_hashes":files,"environment_steps":updates*24*bridge.num_envs,
                "wall_seconds":time.perf_counter()-begin,"actual_learning_rate":alg.learning_rate,
                "checkpoint_seconds":sum(runner.checkpoint_seconds)})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--label")
    p.add_argument("--late",action="store_true")
    p.add_argument("--labels",nargs="+")
    p.add_argument("--queue",default="first-switch")
    a=p.parse_args()
    if a.label:
        run(a.label,a.late)
    else:
        assert a.labels
        run_grid("V3-root-"+a.queue,[(l,"go1study.rootcause_updates",["--label",l]) for l in a.labels],1)


if __name__=="__main__":
    main()

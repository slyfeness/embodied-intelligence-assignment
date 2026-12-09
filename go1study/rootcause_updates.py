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
from tools.v4_protocol import force_receipt,optimizer_receipt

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


def run(label, late=False, v4_plan=None):
    plan_path=ROOT/"configs"/v4_plan if v4_plan else (ROOT/"configs/rootcause_late_controls.json" if late else PLAN)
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
    study_version=plan.get("study_version","v4")
    course_overrides=None
    if study_version in ("v5","v6","v7"):
        locked=ROOT/"configs/v5_course_locked.json"
        assert digest(locked)==plan["course_sha256"]
        selection=load_json(locked)
        assert selection["passed"]
        course_overrides=selection["frozen_course"]
        if plan["cohort"]=="formal":
            assert load_json(ROOT/"results"/f"{study_version}_mechanism_gate.json")["passed"]
    if v4_plan and plan["cohort"]=="formal":
        gate=load_json(ROOT/"results"/f"{study_version}_base_gate.json")
        stable=load_json(ROOT/("results/v4_stable.json" if study_version=="v4" else "source/v4/results/v4_stable.json"))
        assert stable["passed"] and seed in gate["eligible"]
        assert (item["learning_rate"],item["epochs"])==(stable["learning_rate"],stable["epochs"])
        source=ROOT/"logs/base"/str(seed)/"final.pt"
        assert gate["checkpoint_sha256"][str(seed)]==digest(source)
    if late:
        from tools.rootcause_late import exact_ledger_state
        origin=V2/"logs/push"/item["group"]/str(seed)
        index=item["v2_checkpoint_index"]
        source=origin/f"model_{index}.pt"
        cadence=(config()["course"] | load_json(ROOT/"configs/v2.json")["course"])["cadence"]
        course_start=exact_ledger_state(origin,index+1,cadence)
        write_json(folder/"historical_start.json",course_start|{"original_checkpoint":str(source),"checkpoint_sha256":digest(source)})
    v6_session=None
    factory=None
    if study_version=="v6":
        from go1study.v6_session import V6Session
        from tools.v3_eval import base_path
        source=source or base_path(seed)
        v6_session=V6Session(label,item,source,folder)
        factory=v6_session.course_factory()
    if study_version=="v7":
        from go1study.v7_session import V7Session
        source=Path(item["source"])
        assert digest(source)==item["source_sha256"]
        v6_session=V7Session(label,item,source,folder)
        factory=v6_session.course_factory()
    native_group="B1" if item["group"] in ("B1-P","C0","A1","A2") or item["group"].startswith("D") else item["group"]
    runner,env,fixed,initial_checkpoint=construct(seed,native_group,folder,may_push=item.get("may_push",True),
                                                  source=source,course_start=course_start,course_overrides=course_overrides,
                                                  envs=item.get("environments",4096),course_factory=factory)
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
    if v4_plan:
        declared=load_json(ROOT/"configs/v4.json")
        runtime=load_json(folder/"configuration.json")
        alg.num_learning_epochs=item["epochs"]
        params=optimizer_receipt(item["learning_rate"],[float(g["lr"]) for g in alg.optimizer.param_groups],alg.learning_rate)
        assert not alg.optimizer.state and alg.schedule=="fixed" and alg.clip_param==declared["clip_param"]
        assert alg.num_mini_batches==declared["minibatches"]
        assert bridge.num_envs==(item["environments"] if item.get("smoke") else declared["environments"])
        assert runtime["rsl_rl"]["num_steps_per_env"]==declared["steps_per_update"]
        allowed_updates=plan["updates"] if study_version=="v7" else declared["stage2_updates"]
        assert (item.get("smoke") or item["updates"]==allowed_updates) and env.push_training
        allowed_probability=.7 if item["may_push"] else 0.0
        assert env.course["push_episode_probability"]==allowed_probability
        runtime["rsl_rl"]["algorithm"].update(learning_rate=alg.learning_rate,num_learning_epochs=alg.num_learning_epochs)
        write_json(folder/"effective_configuration.json",runtime|{"condition":item,"optimizer_param_groups_lr":params,
                  "full_stage2_command_range":True,"native_rewards":env._config.reward_config.scales.to_dict(),
                  "plan_sha256":digest(plan_path),"experiment_config_sha256":digest(ROOT/"configs/v4.json"),
                  "git_commit":code,"source_model_sha256":load_json(folder/"initialization.json")["baseline_sha256"]})
    monitor=PPOAudit(alg,fixed,bridge)
    mode=env.study["groups"][native_group]["caps"]
    scheduler=v6_session.make_scheduler(env.course,mode) if v6_session else CapScheduler(env.course,mode)
    if v6_session:
        v6_session.initial(runner,scheduler)
    if course_start is not None:
        scheduler.caps[:]=course_start["caps"]
        scheduler.version=course_start["version"]
        scheduler.counts[:]=course_start["counts"]
        scheduler.successes[:]=course_start["successes"]
    start_index=course_start["completed_updates"] if course_start else 0
    ledger=EpisodeLedger(folder,scheduler,env._config.episode_length,env.dt,detailed=study_version in ("v5","v6","v7"))
    original_update=alg.update
    checks=plan["checks"] if v4_plan else [0,*sorted(set([n for n in (1,5,10,25,50,100) if n<=updates]+[updates]))]
    total_force={"active_samples":0,"max_abs_force_N":0.0}
    previous_mean=None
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
        if v4_plan:
            with torch.no_grad():
                raw=alg.storage.actions.flatten(0,1)
                executed_actions=raw.clamp(-1,1)
                stats=[]
                for sample in (raw,executed_actions):
                    scale,center=torch.std_mean(sample,dim=0,unbiased=False)
                    stats.append({"mean_by_joint":center.tolist(),"std_by_joint":scale.tolist()})
                proof["actual_action_distribution"]={"raw":stats[0],"executed_after_native_clip":stats[1]}
                proof["behavior_gaussian"]={
                    "mean_by_joint":alg.storage.mu.mean(dim=(0,1)).tolist(),
                    "mean_std_by_joint":alg.storage.sigma.mean(dim=(0,1)).tolist()}
        if n in checks and n!=0:
            save_sample(folder/f"rollout_{n:04d}_sample.npz",alg.storage,alg.policy)
        return monitor.audit_update(original_update)
    alg.update=update
    original_log=runner.logger.log
    save(0)
    with (folder/"ppo_updates.jsonl").open("w",buffering=1) as stream:
        def log(**kw):
            nonlocal previous_mean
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
            if v4_plan:
                force=executed[:,:,PACKET_COLUMNS.index("signed_force_n")]
                actual=force_receipt(item["may_push"],int(np.count_nonzero(force)),float(np.abs(force).max()))
                total_force["active_samples"]+=actual["active_samples"]
                total_force["max_abs_force_N"]=max(total_force["max_abs_force_N"],actual["max_abs_force_N"])
                actual["cumulative_abs_impulse_Ns"]=float(np.abs(force).sum()*env.dt)
                row["actual_force"]=actual
                row["rollout_action_distribution"]=proof["actual_action_distribution"]
                row["behavior_gaussian"]=proof["behavior_gaussian"]
                row["fixed_probe_actor_mean_by_joint"]=mu.mean(dim=0).tolist()
                reference=baseline_mean if previous_mean is None else previous_mean
                row["clipped_probe_action_delta_mean"]=(mu.clamp(-1,1)-reference.clamp(-1,1)).abs().mean().item()
                row["clipped_probe_action_from_base_mean"]=(mu.clamp(-1,1)-baseline_mean.clamp(-1,1)).abs().mean().item()
                previous_mean=mu
                numeric_keys=("gradient_preclip_max","probe_value_mean","base_to_current_kl_on_frozen_probe")
                bad=(physical["nonfinite_actions"] or physical["nonfinite_physics"] or row["nonfinite_ratios"]
                     or not all(np.isfinite(row[k]) for k in numeric_keys)
                     or any(x["nonfinite"] for x in row["rollout_statistics"].values())
                     or not all(np.isfinite(float(v)) for v in row["loss"].values()))
                row["finite_update"]=not bool(bad)
                if bad:
                    write_json(folder/"numerical_anomaly.json",{"update":n,"row":finite_json(row)})
                optimizer_receipt(item["learning_rate"],row["lr_by_minibatch"],alg.learning_rate)
            stream.write(json.dumps(finite_json(row),allow_nan=False,separators=(",",":"))+"\n")
            if n in checks:
                save(n)
                np.savez_compressed(folder/f"probe_{n:04d}.npz",actor_mean=mu.cpu().numpy(),actor_std=std.cpu().numpy(),
                                    critic=value.cpu().numpy(),**{k:v.cpu().numpy() for k,v in fixed.items()})
            if v6_session:
                v6_session.update_at(n,folder/f"update_{n:04d}.pt",runner,scheduler)
            proof["completed"]=n
            original_log(**kw)
        runner.logger.log=log
        try:
            runner.learn(num_learning_iterations=updates,init_at_random_ep_len=False)
        finally:
            ledger.close()
    assert proof["completed"]==updates and set(files)==set(map(str,checks))
    write_json(folder/"ppo_correctness.json",{"first_rollout":monitor.first_rollout,"actual_timeout":monitor.timeout_proof})
    sample_cost=v6_session.finish(bridge.env_state,ledger.steps,ledger.events) if v6_session else {}
    write_json(folder/"receipt.json",{"condition":item,"checked":checks,"completed_updates":updates,
                "checkpoint_hashes":files,"environment_steps":updates*24*bridge.num_envs,
                "wall_seconds":time.perf_counter()-begin,"actual_learning_rate":alg.learning_rate,
                "checkpoint_seconds":sum(runner.checkpoint_seconds),**sample_cost,
                **({"actual_force":total_force} if v4_plan else {})})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--label")
    p.add_argument("--late",action="store_true")
    p.add_argument("--v4-plan")
    p.add_argument("--labels",nargs="+")
    p.add_argument("--queue",default="first-switch")
    a=p.parse_args()
    if a.label:
        run(a.label,a.late,a.v4_plan)
    else:
        assert a.labels
        run_grid("V3-root-"+a.queue,[(l,"go1study.rootcause_updates",["--label",l]) for l in a.labels],1)


if __name__=="__main__":
    main()

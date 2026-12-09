"""Capture the actual V2 B2 rollout, with fixed parameters and native moving normalizers."""
import argparse
import os
import random
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
import warp

from go1study.environment import PACKET_COLUMNS
from go1study.project import ROOT,config,digest,load_json,write_json
from go1study.training import get_rl_config,registry
from go1study.v3_training import MeasuredBridge,MeasuredCourse,DiagnosticRunner,check_initial
from go1study.v3_ppo_audit import PPOAudit
from mujoco_playground._src.wrapper_torch import _jax_to_torch
from tools.v2_grid import run_grid
from tools.v3_eval import V2,base_path

PROBE=ROOT/"configs/rootcause_probe.json"
CHANNELS=(119,120,121,122)


def norms(policy):
    return {f"{role}_{key}":getattr(module, attr).detach().clone()
            for role,module in (("actor",policy.actor_obs_normalizer),("critic",policy.critic_obs_normalizer))
            for key,attr in (("mean","_mean"),("var","_var"),("std","_std"),("count","count"))}


def masked_value(policy,obs):
    z=policy.critic_obs_normalizer(policy.get_critic_obs(obs))
    zm=z.clone()
    zm[...,list(CHANNELS)]=0
    return z,policy.critic(zm)


def append(series,values):
    for key,v in values.items():
        series.setdefault(key,[]).append(v.detach().clone())


def numpy(arr):
    return arr.detach().cpu().numpy()


def stacks(series):
    return {k:numpy(torch.stack(v)) for k,v in series.items()}


def construct(seed,group,folder,may_push=True,envs=4096,source=None,course_start=None,course_overrides=None,
              course_factory=None):
    frozen=load_json(V2/"configs/v2_training_frozen.json")
    core=load_json(ROOT/"configs/v2.json")
    settings=config()
    settings["course"].update(core["course"])
    if course_overrides is not None:
        settings["course"].update(course_overrides)
    if not may_push:
        settings["course"]["push_episode_probability"]=0.0
    runtime_seed=seed+core["stage2_rng_offset"]
    random.seed(runtime_seed)
    np.random.seed(runtime_seed)
    torch.manual_seed(runtime_seed)
    torch.set_num_threads(2)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    factory=course_factory or MeasuredCourse
    course=factory(settings,group,1000,24,envs,"push",frozen["weights"])
    if course_start is not None:
        course.base_caps=jnp.asarray(course_start["caps"],dtype=jnp.float32)
        course.starting_version=course_start["version"]
    bridge=MeasuredBridge(course,envs,runtime_seed,None,24,device_rank=0,
                         randomization_fn=registry.get_domain_randomizer(settings["task"]))
    cfg=get_rl_config(settings["task"])
    cfg.obs_groups={"policy":["state"],"critic":["privileged_state"]}
    cfg.seed=runtime_seed
    cfg.logger="tensorboard"
    cfg.num_steps_per_env=24
    cfg.max_iterations=1000
    cfg.save_interval=1000000
    raw=cfg.to_dict()
    write_json(folder/"configuration.json",{"seed":seed,"runtime_seed":runtime_seed,"rsl_rl":raw,
               "cpu_and_sim_settings":settings,"native_stage2_group":group,"envs":envs,"may_push":may_push,
               "config_sha256":digest(PROBE),"slurm_job":os.environ.get("SLURM_JOB_ID"),
               "slurm_step":os.environ.get("SLURM_STEP_ID"),"gpu":torch.cuda.get_device_name(0)})
    runner=DiagnosticRunner(bridge,raw,log_dir=str(folder),device="cuda:0")
    source=source if source is not None else base_path(seed)
    raw_state=torch.load(source,map_location="cpu",weights_only=False)
    runner.alg.policy.load_state_dict(raw_state["model_state_dict"],strict=True)
    probe,initial=check_initial(runner,source,raw_state,folder)
    assert not runner.alg.optimizer.state
    write_json(folder/"initialization.json",initial)
    return runner,course,probe,raw_state


def capture(seed):
    cfg=load_json(PROBE)
    folder=ROOT/"results/frozen_rollout"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists():
        return
    if (folder/"configuration.json").exists():
        raise RuntimeError(f"Existing incomplete capture {folder}")
    runner,env,probe,original=construct(seed,cfg["native_group"],folder,envs=cfg["envs"])
    alg=runner.alg
    policy=alg.policy
    bridge=runner.env
    monitor=PPOAudit(alg,probe,bridge)
    with torch.inference_mode():
        obs=bridge.get_observations()
        status=_jax_to_torch(bridge.env_state.info["study_planned"]).bool()
        yes=torch.where(status)[0][:cfg["trace_planned_indices"]]
        no=torch.where(~status)[0][:cfg["trace_unplanned_indices"]]
        selected=torch.cat((yes,no))
        initial_norms=norms(policy)
        assert len(selected)==cfg["trace_planned_indices"]+cfg["trace_unplanned_indices"]
        all_windows=[]
        raw_path=folder/"raw"
        raw_path.mkdir()
        cols={name:i for i,name in enumerate(PACKET_COLUMNS)}
        snapshots=[]
        for window in range(cfg["frozen_rollouts"]):
            series={}
            before_norms={}
            vals={}
            for _ in range(cfg["rollout_steps"]):
                append(before_norms,norms(policy))
                raw_obs=obs
                action=alg.act(raw_obs)
                active_obs=raw_obs[selected]
                z,cf=masked_value(policy,active_obs)
                start_values=alg.transition.values[selected].clone()
                append(series,{"raw_actor":active_obs["state"],"raw_critic":active_obs["privileged_state"],
                               "norm_actor":policy.actor_obs_normalizer(active_obs["state"]),"norm_critic":z,
                               "value":start_values,"value_masked":cf,
                               "raw_action":action[selected],"old_logp":alg.transition.actions_log_prob[selected],
                               "old_mu":alg.transition.action_mean[selected],"old_std":alg.transition.action_sigma[selected]})
                obs,reward,done,extras=bridge.step(action)
                packet,_=bridge.pending.pop()
                bridge.counts.clear()
                raw_next=obs[selected]["privileged_state"]
                append(series,{"reward_raw":reward[selected],"done":done[selected],"timeout":extras["time_outs"][selected],
                               "raw_critic_next":raw_next,"norm_critic_next_before":policy.critic_obs_normalizer(raw_next),
                               "actual_action":_jax_to_torch(bridge.env_state.info["v3_action"])[selected],
                               "episode_packet":packet[selected,:len(PACKET_COLUMNS)]})
                for name in bridge.env_state.metrics:
                    if name.startswith("reward/"):
                        append(series,{name.replace("/","_"):_jax_to_torch(bridge.env_state.metrics[name])[selected]})
                alg.process_env_step(obs,reward,done,extras)
                append(series,{"norm_critic_next_after":policy.critic_obs_normalizer(raw_next)})
            alg.compute_returns(obs)
            st=alg.storage
            end=norms(policy)
            last=policy.evaluate(obs).detach()
            _,last_masked=masked_value(policy,obs[selected])
            raw_adv=st.returns-st.values
            vals.update(rewards=numpy(st.rewards[:,selected]),returns=numpy(st.returns[:,selected]),
                        advantages=numpy(st.advantages[:,selected]),last_value=numpy(last[selected]),last_value_masked=numpy(last_masked),
                        factual_adv_mean=numpy(raw_adv.mean()),factual_adv_std=numpy(raw_adv.std()),
                        selected_env_ids=numpy(selected),selected_initially_planned=numpy(status[selected]))
            vals.update(stacks(series))
            vals.update({f"norm_step_{k}":v for k,v in stacks(before_norms).items()})
            vals.update({f"norm_end_{k}":numpy(v) for k,v in end.items()})
            block=raw_path/f"window_{window+1:02d}.npz"
            np.savez_compressed(block,**vals)
            positive=vals["episode_packet"][...,cols["signed_force_n"]]
            all_windows.append({"rollout":window+1,"raw_trace":str(block.relative_to(ROOT)),
                                "sha256":digest(block),"force_nonzero":int(np.count_nonzero(np.abs(positive)>1e-8))})
            if window==0:
                full=folder/"first_rollout_full.npz"
                sample={"raw_actor":numpy(st.observations["state"]),"raw_critic":numpy(st.observations["privileged_state"]),
                        "action":numpy(st.actions),"mu":numpy(st.mu),"std":numpy(st.sigma),
                        "old_logp":numpy(st.actions_log_prob),"values":numpy(st.values),"rewards":numpy(st.rewards),
                        "returns":numpy(st.returns),"advantages":numpy(st.advantages),"dones":numpy(st.dones)}
                sample.update({f"norm_step_{k}":v for k,v in stacks(before_norms).items()})
                sample.update({f"norm_end_{k}":numpy(v) for k,v in end.items()})
                np.savez_compressed(full,**sample)
                for key in ("raw_actor","raw_critic","action","mu","std","old_logp","values","rewards","returns","advantages","dones"):
                    sample[key]=sample[key][:,selected.cpu().numpy()]
                np.savez_compressed(folder/"first_rollout_sample.npz",**sample)
            alg.storage.clear()
            monitor.updates+=1
            print(f"Frozen {seed} window {window+1}/{cfg['frozen_rollouts']} nonzero force entries {all_windows[-1]['force_nonzero']}",flush=True)
        rows={f"initial_{k}":numpy(v) for k,v in initial_norms.items()}
        rows["critic_first_layer_force_weights"]=numpy(next(policy.critic.parameters())[:,list(CHANNELS)])
        for key,p in policy.named_parameters():
            assert torch.equal(p.cpu(),original["model_state_dict"][key])
        assert not alg.optimizer.state
        np.savez_compressed(folder/"initial_statistics.npz",**rows)
        write_json(folder/"receipt.json",{"seed":seed,"model_sha256":digest(base_path(seed)),"spec_sha256":digest(PROBE),
                    "params_unchanged":True,"optimizer_steps":0,"trace_fields":list(PACKET_COLUMNS),
                    "first_rollout_full_sha256":digest(full),"windows":all_windows,
                    "actual_bridge_proof":monitor.first_rollout,"actual_timeout_proof":monitor.timeout_proof})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed is None:
        s=load_json(PROBE)["frozen_rollout_seeds"]
        run_grid("V3-root-frozen",[(str(i),"go1study.rootcause_probe",["--seed",str(i)]) for i in s],1)
    else:
        capture(a.seed)


if __name__=="__main__":
    main()

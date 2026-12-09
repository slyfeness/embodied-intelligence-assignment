"""Compare frozen policy paths and replay actual timeout and fall reset boundaries."""
import argparse
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
from mujoco_playground._src.wrapper_torch import _jax_to_torch, _torch_to_jax
import numpy as np
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch
import warp

from eval.run import load_policy
from train.bridge import CourseBridge
from train.run import dump, policy_config, sha

HISTORY=("last_act","last_last_act","feet_air_time","last_contact","swing_peak")
INFO=HISTORY+("command","steps_until_next_cmd","steps","truncation","grid_cell","grid_totals","grid_packet")
SIZE=16


def cpu(x):
    return np.asarray(x)


def pack(state, i):
    return dict(
        info={name:cpu(state.info[name][i]).tolist() for name in INFO if name in state.info},
        obs=cpu(state.obs["state"][i]).tolist(),critic=cpu(state.obs["privileged_state"][i]).tolist(),
        qpos=cpu(state.data.qpos[i]).tolist(),qvel=cpu(state.data.qvel[i]).tolist(),
        motor_targets=cpu(state.data.ctrl[i]).tolist(),done=bool(state.done[i]),reward=float(state.reward[i]),
        reward_parts={k:float(v[i]) for k,v in state.metrics.items()})


def actor_input(state):
    return TensorDict({"state":_jax_to_torch(state.obs["state"])},batch_size=[SIZE])


def maxdiff(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0.))


def compare(source, out, bridge):
    options=policy_config(101)
    runner=OnPolicyRunner(bridge,options.to_dict(),None,device="cuda:0")
    policy_parity=[]
    for model in ("B_101","B_202","F_202"):
        cp=source/"logs/formal"/model/"update_1000.pt"
        runner.load(str(cp),load_optimizer=False,map_location="cpu")
        training=runner.get_inference_policy(device="cuda:0")
        evaluating=load_policy(cp)
        with np.load(Path("stage1/data/m2")/model/"steps.npz",allow_pickle=False) as g:
            take=g["valid"] & ((np.arange(1000)[:,None]%100)==0)
            with torch.inference_mode():
                obs=TensorDict({"state":torch.tensor(g["state_pre"][take],device="cuda:0"),
                     "privileged_state":torch.tensor(g["critic_pre"][take],device="cuda:0")},batch_size=[int(take.sum())])
                predicted_a=training(obs).cpu().numpy()
                predicted_b=evaluating.act_inference(obs).cpu().numpy()
            initial=cpu(bridge.native._default_pose)
            clip=np.clip(g["actor_mean"][take],-1,1)
            means=maxdiff(predicted_a,predicted_b)
            maxima={k:float(torch.max(abs(t-evaluating.state_dict()[k])).item())
                    for k,t in runner.alg.policy.state_dict().items() if "normalizer" in k and t.numel()}
            assert maxima
            policy_parity.append(dict(model=model,checkpoint_sha256=sha(cp),full_observations=int(take.sum()),
                actor_fields=48,critic_fields=123,command_offset=45,
                max_command_in_obs=maxdiff(g["state_pre"][take][:,45:48],g["command"][take]),
                normalization_max_abs=max(maxima.values()),norm_buffers=maxima,actor_mean_max_abs=means,
                trace_vs_reload_max_abs=maxdiff(predicted_b,g["actor_mean"][take]),
                execution_clamp_max_abs=maxdiff(clip,g["actor_executed"][take]),
                default_joint_target=initial.tolist(),scale=float(bridge.runtime_config.action_scale),
                motor_target_max_abs=maxdiff(g["ctrl"][take],initial+clip*bridge.runtime_config.action_scale),
                ctrl_dt=bridge.native.dt,sim_dt=float(bridge.native.mj_model.opt.timestep),
                actuator_gain=bridge.native.mj_model.actuator_gainprm[:,0].tolist(),
                actuator_bias=bridge.native.mj_model.actuator_biasprm[:,1:3].tolist()))
    dump(out/"policy_parity.json",policy_parity)


def clear_history(state,i):
    info=dict(state.info)
    for name in HISTORY:
        info[name]=info[name].at[i].set(jnp.zeros_like(info[name][i]))
    return state.replace(info=info)


def reset_example(bridge, policy, mode):
    live=bridge.reset_fn(bridge.key_reset)
    random_actions=torch.Generator(device="cuda:0").manual_seed(676969)
    clock=0
    mask=bridge.mask
    inner=jax.jit(bridge.env.env.step)
    with torch.inference_mode():
        for tick in range(1,1301):
            before=live
            choices=policy.act_inference(actor_input(before))
            if mode=="fall":
                choices=choices+.7*torch.randn(choices.shape,device="cuda:0",generator=random_actions)
            act=_torch_to_jax(choices.clamp(-1,1))
            live,mask=bridge.compiled_step(before,act,mask,jnp.int32(tick))
            ended=cpu(live.done).astype(bool)
            trunc=cpu(live.info["truncation"]).astype(bool)
            match=np.flatnonzero(ended & (trunc if mode=="timeout" else ~trunc))
            if len(match):
                i=int(match[0])
                clock=tick
                break
        if not clock:
            raise RuntimeError(f"No real {mode} boundary in the audit window")
        information=dict(before.info)
        information["steps"]=jnp.where(before.done,jnp.zeros_like(information["steps"]),information["steps"])
        no_reset=inner(before.replace(info=information,done=jnp.zeros_like(before.done)),act)
        p=cpu(live.info["grid_packet"][i])
        old_cell=cpu(before.info["grid_cell"][i])
        old_cmd=cpu(before.info["command"][i])
        assert np.array_equal(old_cell,p[:2]) and np.allclose(old_cmd[[0,2]],p[2:4])
        assert mode!="timeout" or p[6]==1000
        assert mode!="fall" or p[7]>0
        before_recovery=pack(before,i)
        terminal=pack(no_reset,i)
        actual_initial=pack(live,i)
        other=clear_history(live,i)
        cleared_initial=pack(other,i)
        futures=[]
        for k in range(1,6):
            x=policy.act_inference(actor_input(live)).clamp(-1,1)
            y=policy.act_inference(actor_input(other)).clamp(-1,1)
            live,_=bridge.compiled_step(live,_torch_to_jax(x),mask,jnp.int32(clock+k))
            other,_=bridge.compiled_step(other,_torch_to_jax(y),mask,jnp.int32(clock+k))
            futures.append(dict(step=k,actual=pack(live,i),cleared=pack(other,i),
                    action_max_abs=float(torch.max(abs(x[i]-y[i])).item()),
                    xyz_max_abs=maxdiff(cpu(live.data.qpos[i,:3]),cpu(other.data.qpos[i,:3])),
                    actor_obs_max_abs=maxdiff(cpu(live.obs["state"][i]),cpu(other.obs["state"][i])),
                    reward_actual=float(live.reward[i]),reward_cleared=float(other.reward[i])))
    return dict(kind=mode,global_control_step=clock,lane=i,before=before_recovery,
        terminal_before_autoreset=terminal,after_autoreset=actual_initial,pair_clear_history=cleared_initial,
        history_retained={key:actual_initial["info"][key]==terminal["info"][key] for key in HISTORY},
        training_feedback_packet=p.tolist(),full_horizon_scores=(p[4:6]/1000).tolist(),
        feedback_eligible=bool(p[6]==1000 and p[7]==0 and np.isfinite(p).all()),next_steps=futures)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    settings=json.loads(Path("configs/frozen.json").read_text())
    spec=settings["training"]|dict(bounds=settings["bounds"],threshold=settings["threshold"],environments=SIZE)
    bridge=CourseBridge("F",80667,spec)
    compare(args.source,out,bridge)
    policy=load_policy(args.source/"logs/formal/B_101/update_1000.pt")
    for mode in ("timeout","fall"):
        row=reset_example(bridge,policy,mode)
        dump(out/f"{mode}.json",row)
        print(mode,row["global_control_step"],row["history_retained"],flush=True)


if __name__=="__main__":
    main()

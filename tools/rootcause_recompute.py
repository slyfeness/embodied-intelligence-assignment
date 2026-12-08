"""Recompute H1 and H2 from frozen physical rollouts and the source checkpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eval.model import load_actor
from go1study.project import ROOT,digest,load_json,write_json
from go1study.v3_ppo_audit import gae_targets,gaussian_kl,log_prob
from tools.v2_stats import dump
from tools.v3_eval import base_path

SPEC=ROOT/"configs/rootcause_probe.json"
CHANNELS=(119,120,121,122)
EPS=.01


def tensor(x):
    return torch.from_numpy(np.array(x))


def scalars(a):
    x=np.asarray(a,dtype=np.float64)
    assert np.isfinite(x).all()
    if not x.size:
        return {"n":0}
    q=np.percentile(x,[0,1,5,50,95,99,100])
    return {"n":int(x.size),"mean":float(x.mean()),"sd":float(x.std()),
            "min":float(q[0]),"p01":float(q[1]),"p05":float(q[2]),"median":float(q[3]),
            "p95":float(q[4]),"p99":float(q[5]),"max":float(q[6])}


def ratio_summary(new,old,clip=.2):
    ratio=(new-old).exp()
    return scalars((new-old).numpy())|{"ratio":scalars(ratio.numpy()),
                                      "outside_clip":float(((ratio-1).abs()>clip).float().mean())}


def probabilities(folder,policy,is_sample=False):
    path=folder/("first_rollout_sample.npz" if is_sample else "first_rollout_full.npz")
    frames=np.load(path)
    old=tensor(frames["old_logp"]).squeeze(-1)
    actions=tensor(frames["action"])
    saved_mu,saved_std=tensor(frames["mu"]),tensor(frames["std"])
    states,privileged=tensor(frames["raw_actor"]),tensor(frames["raw_critic"])
    expected_log=log_prob(actions,saved_mu,saved_std)
    stats={name:tensor(frames[name]) for name in frames.files if name.startswith("norm_")}
    z_then=(states-stats["norm_step_actor_mean"])/(stats["norm_step_actor_std"]+EPS)
    z_after=(states-stats["norm_end_actor_mean"])/(stats["norm_end_actor_std"]+EPS)
    z_frozen=(states-stats["norm_step_actor_mean"][:1])/(stats["norm_step_actor_std"][:1]+EPS)
    now=policy.actor(z_after)
    then=policy.actor(z_then)
    frozen=policy.actor(z_frozen)
    z_c_old=(privileged-stats["norm_step_critic_mean"])/(stats["norm_step_critic_std"]+EPS)
    z_c_new=(privileged-stats["norm_end_critic_mean"])/(stats["norm_end_critic_std"]+EPS)
    value_old, value_new=policy.critic(z_c_old),policy.critic(z_c_new)
    values=tensor(frames["values"])
    assert torch.allclose(expected_log,old,atol=2e-4,rtol=1e-5)
    assert torch.allclose(then,saved_mu,atol=3e-4,rtol=3e-5)
    assert torch.allclose(value_old,values,atol=3e-4,rtol=3e-5)
    result={"tensor_file":str(path.relative_to(ROOT)),"sha256":digest(path),"shape":list(actions.shape),
            "saved_logprob_error":float((expected_log-old).abs().max()),
            "replay_at_behavior_normalizer":ratio_summary(log_prob(actions,then,saved_std),old),
            "before_optimization_current_norm":ratio_summary(log_prob(actions,now,saved_std),old),
            "consistent_fixed_normalizer":ratio_summary(log_prob(actions,frozen,saved_std),log_prob(actions,frozen,saved_std)),
            "with_fixed_initial_norm_against_actual_behavior":ratio_summary(log_prob(actions,frozen,saved_std),old),
            "actor_normalization_only_kl":scalars(gaussian_kl(saved_mu,saved_std,now,saved_std).numpy()),
            "critic_normalization_value_delta":scalars((value_new-value_old).numpy()),
            "actor_count_start":int(stats["norm_step_actor_count"][0]),"actor_count_end":int(stats["norm_end_actor_count"]),
            "critic_count_start":int(stats["norm_step_critic_count"][0]),"critic_count_end":int(stats["norm_end_critic_count"])}
    return result


def critic_paths(folder,policy,receipt,gamma,lam):
    data={k:[] for k in ("window","control_tick","env_id","raw_critic_force","norm_critic_force","force_magnitude",
                        "reward","value","value_masked","return","return_masked","advantage","advantage_masked")}
    for item in receipt["windows"]:
        path=ROOT/item["raw_trace"]
        assert digest(path)==item["sha256"]
        fr=np.load(path)
        obs=tensor(fr["raw_critic"])
        normalized=(obs-tensor(fr["norm_step_critic_mean"]))/(tensor(fr["norm_step_critic_std"])+EPS)
        assert torch.allclose(normalized,tensor(fr["norm_critic"]),atol=3e-5,rtol=1e-5)
        value=policy.critic(normalized)
        masked=normalized.clone()
        masked[...,list(CHANNELS)]=0
        masked_value=policy.critic(masked)
        actual=tensor(fr["value"])
        nvalue_masked=tensor(fr["value_masked"])
        assert torch.allclose(value,actual,atol=4e-4,rtol=5e-5)
        assert torch.allclose(masked_value,nvalue_masked,atol=4e-4,rtol=5e-5)
        last_obs=tensor(fr["raw_critic_next"][-1])
        z_next=(last_obs-tensor(fr["norm_end_critic_mean"]))/(tensor(fr["norm_end_critic_std"])+EPS)
        end_value=policy.critic(z_next)
        z_next[...,list(CHANNELS)]=0
        end_masked=policy.critic(z_next)
        assert torch.allclose(end_value,tensor(fr["last_value"]),atol=4e-4,rtol=5e-5)
        assert torch.allclose(end_masked,tensor(fr["last_value_masked"]),atol=4e-4,rtol=5e-5)
        reward=tensor(fr["reward_raw"]).unsqueeze(-1)
        timeout=tensor(fr["timeout"]).unsqueeze(-1)
        done=tensor(fr["done"]).unsqueeze(-1)
        actual_input=reward+gamma*actual*timeout
        assert torch.allclose(actual_input,tensor(fr["rewards"]),atol=2e-5,rtol=1e-5)
        realized=gae_targets(actual_input,done,actual,tensor(fr["last_value"]),gamma,lam)
        assert torch.allclose(realized,tensor(fr["returns"]),atol=1e-4,rtol=1e-5)
        normalized_advantage=(realized-actual-float(fr["factual_adv_mean"]))/(float(fr["factual_adv_std"])+1e-8)
        assert torch.allclose(normalized_advantage,tensor(fr["advantages"]),atol=1e-4,rtol=1e-5)
        masked_return=gae_targets(reward+gamma*nvalue_masked*timeout,done,nvalue_masked,tensor(fr["last_value_masked"]),gamma,lam)
        t,n=obs.shape[:2]
        step=np.repeat(np.arange((item["rollout"]-1)*t,item["rollout"]*t),n)
        raw_force=obs[...,list(CHANNELS)].numpy().reshape(-1,4)
        data["control_tick"].append(step)
        data["window"].append(np.full(t*n,item["rollout"]))
        data["env_id"].append(np.tile(fr["selected_env_ids"],t))
        data["raw_critic_force"].append(raw_force)
        data["norm_critic_force"].append(normalized[...,list(CHANNELS)].numpy().reshape(-1,4))
        data["force_magnitude"].append(np.linalg.norm(raw_force[:,:3],axis=-1))
        for field,array in (("reward",reward),("value",actual),("value_masked",nvalue_masked),("return",realized),
                            ("return_masked",masked_return),("advantage",realized-actual),("advantage_masked",masked_return-nvalue_masked)):
            data[field].append(array.numpy().reshape(-1))
    combined={k:np.concatenate(v) for k,v in data.items()}
    actual_force=combined["force_magnitude"]>1e-8
    marked=combined["raw_critic_force"][:,3]>.5
    groups={"applied_force":actual_force,"flag_without_force":~actual_force&marked,"neither":~actual_force&~marked}
    results={}
    for name,mask in groups.items():
        selection={k:v[mask] for k,v in combined.items()}
        results[name]={
          "steps":int(mask.sum()),"raw_force_magnitude":scalars(selection["force_magnitude"]),
          "normalized_channel_119_122":{str(i):scalars(selection["norm_critic_force"][:,j]) for j,i in enumerate(CHANNELS)},
          "raw_advantage_delta":scalars(selection["advantage"]-selection["advantage_masked"]),
          "raw_advantage_delta_abs":scalars(np.abs(selection["advantage"]-selection["advantage_masked"])),
          "value_delta":scalars(selection["value"]-selection["value_masked"]),
          "value_delta_abs":scalars(np.abs(selection["value"]-selection["value_masked"])),
          "value_original":scalars(selection["value"]),"value_masked":scalars(selection["value_masked"]),
          "return_delta":scalars(selection["return"]-selection["return_masked"]),"reward":scalars(selection["reward"])}
    return results,combined


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample-only",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--weights",type=Path,help="Directory containing <seed>/final.pt from the base-input release")
    a=p.parse_args()
    settings=load_json(SPEC)
    seeds=a.seeds or settings["frozen_rollout_seeds"]
    torch.set_num_threads(4)
    out=ROOT/"results/recomputed"
    out.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        folder=ROOT/"results/frozen_rollout"/str(seed)
        receipt=load_json(folder/"receipt.json")
        checkpoint=a.weights/str(seed)/"final.pt" if a.weights else base_path(seed)
        assert receipt["model_sha256"]==digest(checkpoint)
        policy=load_actor(checkpoint,"cpu")
        with torch.inference_mode():
            result=probabilities(folder,policy,a.sample_only)
            print("probability",seed,result["before_optimization_current_norm"]["outside_clip"],flush=True)
            if a.sample_only:
                write_json(out/f"{seed}_probability_sample.json",result)
                continue
            config=load_json(folder/"configuration.json")["rsl_rl"]["algorithm"]
            h1,values=critic_paths(folder,policy,receipt,config["gamma"],config["lam"])
            write_json(out/f"{seed}_probability.json",result)
            write_json(out/f"{seed}_critic.json",h1)
            rows=[]
            for i in range(len(values["window"])):
                flat={k:(int(v[i]) if k in ("window","control_tick","env_id") else float(v[i])) for k,v in values.items()
                      if k not in ("raw_critic_force","norm_critic_force")}
                for j,k in enumerate(CHANNELS):
                    flat[f"raw_{k}"]=float(values["raw_critic_force"][i,j])
                    flat[f"normalized_{k}"]=float(values["norm_critic_force"][i,j])
                rows.append(flat)
            dump(out/f"{seed}_critic_trace.csv",rows)
            # Record the earliest real force on the pre-registered fixed indices.
            shocked=np.flatnonzero(values["force_magnitude"]>1e-8)
            if len(shocked):
                first=shocked[0]
                case=values["env_id"][first]
                ctx=[r for r in rows if r["env_id"]==case and abs(r["control_tick"]-values["control_tick"][first])<=12]
                dump(out/f"{seed}_first_force_excerpt.csv",ctx)
            print("critic",seed,{k:(v["steps"],v["value_delta_abs"].get("median")) for k,v in h1.items()},flush=True)


if __name__=="__main__":
    main()

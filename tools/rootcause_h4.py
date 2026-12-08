"""No-update tests on the actual Stage 2 bridge and tested wrappers."""
import argparse
import random

import numpy as np
import torch

from go1study.project import ROOT,load_json,write_json
from go1study.rootcause_probe import construct,PROBE
from go1study.v3_ppo_audit import PPOAudit
from go1study.v3_training import motion_rows
from tools.v2_grid import run_grid


def run(seed):
    root=ROOT/"results/environment_checks"/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    if (root/"receipt.json").exists():
        return
    until_first_possible_push=150
    result={}
    reference=None
    for name in ("deterministic","planned_deterministic","sampled"):
        samples=root/name
        samples.mkdir(exist_ok=True)
        runner, env, fixed, original=construct(seed,"B2",samples,may_push=name=="planned_deterministic",envs=512)
        alg,bridge=runner.alg,runner.env
        # Keep the policy distribution fixed to compare the pretrained actions.
        alg.policy.update_normalization=lambda _: None
        stochastic=name=="sampled"
        monitor=PPOAudit(alg,fixed,bridge) if stochastic else None
        horizon=env._config.episode_length
        max_steps=until_first_possible_push if name=="planned_deterministic" else horizon
        if stochastic:
            max_steps=((horizon+23)//24)*24
        torch.manual_seed(seed+10000)
        marks=[]
        ended=[]
        action_counts=[]
        boundary={}
        with torch.inference_mode():
            obs=bridge.get_observations()
            pending=torch.ones(bridge.num_envs,dtype=torch.bool,device="cuda:0")
            for tick in range(max_steps):
                action=alg.act(obs) if stochastic else alg.policy.act_inference(obs)
                obs,reward,done,extras=bridge.step(action)
                packet,_=bridge.pending.pop()
                bridge.counts.clear()
                if name!="sampled" and tick<until_first_possible_push:
                    marks.append((obs["state"],obs["privileged_state"],reward,done))
                mask=done.bool()&pending
                action_counts.append(torch.stack((pending.sum()*12,((action.abs()>1)&pending[:,None]).sum())))
                ended.append(packet[mask])
                pending=pending&~done.bool()
                if stochastic:
                    alg.process_env_step(obs,reward,done,extras)
                    if alg.storage.step==24:
                        alg.compute_returns(obs)
                        alg.storage.clear()
                        monitor.updates+=1
                if name=="sampled" and "example" not in boundary and bool(done.any()):
                    i=int(torch.where(done.bool())[0][0])
                    boundary["example"]={"step":tick+1,"env":i,"next_obs_command":obs["state"][i,45:48].cpu().tolist(),
                                         "last_action_in_next_obs":obs["state"][i,33:45].cpu().tolist(),
                                         "termination_packet_uses_previous_command":float(packet[i,5]),"timeout":bool(extras["time_outs"][i])}
            n,clip=torch.stack(action_counts).sum(0).cpu().tolist()
            rows=torch.cat(ended).cpu().numpy()
            frozen={k:v.detach().cpu() for k,v in alg.policy.state_dict().items()}
            assert all(torch.equal(t,original["model_state_dict"][k]) for k,t in frozen.items())
            if name=="deterministic":
                reference=tuple(torch.stack(k).cpu() for k in zip(*marks))
            if name=="planned_deterministic":
                arrays=tuple(torch.stack(k).cpu() for k in zip(*marks))
                comparisons={k:{"exact":torch.equal(x,y),"max_abs":(x.float()-y.float()).abs().max().item()}
                             for k,x,y in zip(("actor_observation","critic_observation","reward","done"),reference,arrays)}
                np.savez_compressed(root/"before_possible_force_sample.npz",
                                    **{f"{key}_{mode}":arr[:,:12].numpy() for key,x,y in zip(("actor","critic","reward","done"),reference,arrays)
                                       for mode,arr in (("off",x),("planned",y))})
                result["planned_vs_off_before_force"]={"control_steps":max_steps,"environments":bridge.num_envs,
                                                        "comparison":comparisons}
            else:
                assert len(rows)==bridge.num_envs
                result[name]={"completed_first_episodes":len(rows),"act_clip_fraction":clip/n,
                              "bands":motion_rows(rows,env._config.episode_length,env.study["evaluation"]["post_failure_speed_error"]),
                              "boundary_example":boundary}
                if monitor:
                    result[name]["gaussian_and_timeout"]={"first":monitor.first_rollout,"timeout":monitor.timeout_proof}
            assert not alg.optimizer.state
    write_json(root/"receipt.json",result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed:
        run(a.seed)
    else:
        run_grid("V3-root-environment",[(str(s),"tools.rootcause_h4",["--seed",str(s)]) for s in (404,808)],1)


if __name__=="__main__":
    main()

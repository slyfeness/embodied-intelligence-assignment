"""Translate the frozen Brax Actor to an independently testable TorchScript model."""
import argparse
import json
from pathlib import Path

from brax.io import model
import jax
import jax.numpy as jp
import numpy as np
import torch

from brax_diagnostics.plan import write_json
from paper_course.evaluate import ROOT, load_policy
from paper_course.nominal_assay import Recorder, sha


class ExportedActor(torch.nn.Module):
    def __init__(self,params,default_pose):
        super().__init__()
        normalizer,network,_=params
        self.register_buffer("obs_mean",torch.as_tensor(np.array(normalizer.mean["state"])))
        self.register_buffer("obs_std",torch.as_tensor(np.array(normalizer.std["state"])))
        self.register_buffer("default_pose",torch.as_tensor(np.array(default_pose)))
        modules=[]
        layers=network["params"]
        assert list(sorted(layers))==["hidden_0","hidden_1","hidden_2","hidden_3"]
        for i in range(4):
            mapping=layers[f"hidden_{i}"]
            k,b=np.array(mapping["kernel"]),np.array(mapping["bias"])
            linear=torch.nn.Linear(*k.shape)
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(k.T.copy()))
                linear.bias.copy_(torch.from_numpy(b))
            modules.append(linear)
            if i!=3:
                modules.append(torch.nn.SiLU())
        self.network=torch.nn.Sequential(*modules)
        assert bool((self.obs_std>0).all())

    def forward(self,observation:torch.Tensor):
        logits=self.network((observation-self.obs_mean)/self.obs_std)
        return torch.tanh(logits[...,:12])

    @torch.jit.export
    def motor_targets(self,observation:torch.Tensor):
        return self.default_pose + .5 * self.forward(observation)


def export(weight,out,case_seed):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False,parents=True)
    cfg=json.loads((ROOT/"configs"/"frozen.json").read_text())
    params=model.load_params(weight)
    env=Recorder("straight",cfg["eval_options"],16,"jax")
    cases=jax.random.split(jax.random.PRNGKey(590001),16)
    zero=jp.zeros(16,dtype=jp.float32)
    commands=jp.tile(jp.array([[.8,0.,0.]],dtype=jp.float32),(16,1))
    obs=jax.jit(jax.vmap(env.reset_case))(cases,commands,zero,zero).obs
    native=load_policy(params,obs,env.action_size)
    default_infer=jax.jit(native)
    default_action=default_infer(obs,jax.random.PRNGKey(0))[0]
    def full_float(observations,key):
        with jax.default_matmul_precision("highest"):
            return native(observations,key)
    infer=jax.jit(full_float)
    expected=infer(obs,jax.random.PRNGKey(0))[0]
    default_drift=float(np.max(np.abs(np.asarray(default_action)-np.asarray(expected))))
    compiled=torch.jit.script(ExportedActor(params,env._default_pose).eval())
    target=out/"actor.jit"
    compiled.save(str(target))
    restored=torch.jit.load(str(target),map_location="cpu")
    max_abs=0.
    with torch.inference_mode():
        initial=torch.from_numpy(np.array(obs["state"]))
        got=restored(initial).numpy()
        np.testing.assert_allclose(got,np.asarray(expected),rtol=0.,atol=cfg["export_action_absolute_tolerance"])
        max_abs=float(np.max(np.abs(got-np.asarray(expected))))
    release_check(out,restored,infer,initial,env,case_seed,max_abs,cfg)
    receipt=json.loads((out/"verification.json").read_text())
    receipt.update(native_sha256=sha(weight),export_sha256=sha(target),export_kind="TorchScript CPU",
                   state_dim=48,normalized_action_dim=12,motor_scale=.5,
                   native_comparison_precision="float32 highest",
                   native_default_vs_highest_max_abs_on_reset_probe=default_drift)
    write_json(out/"verification.json",receipt)


def release_check(out,restored,native,initial,env,case_seed,max_abs,cfg):
    reset=jax.jit(jax.vmap(env.reset_case))
    advance=jax.jit(jax.vmap(env.tick))
    n=16
    keys=jax.random.split(jax.random.PRNGKey(case_seed),n).at[0].set(jax.random.PRNGKey(case_seed))
    command=jp.tile(jp.array([[.8,0.,0.]],dtype=jp.float32),(n,1))
    state=reset(keys,command,jp.zeros(n),jp.zeros(n))
    frames=[]
    obs_checks=[]
    # Advancing only the exported policy retains an independent complete simulation.
    with torch.inference_mode():
        for tick in range(1000):
            sample=np.asarray(state.obs["state"])
            act=restored(torch.from_numpy(sample.copy())).numpy()
            if tick%20==0:
                ref=np.asarray(native(state.obs,jax.random.PRNGKey(0))[0])
                assert np.isfinite(act).all() and np.isfinite(ref).all(),tick
                max_abs=max(max_abs,float(np.max(np.abs(act-ref))))
                obs_checks.extend(zip(sample,act,ref,strict=True))
            state,packet,_=advance(state,jp.asarray(act))
            arr=np.asarray(packet)
            assert np.isfinite(arr[0]).all(),tick
            frames.append(arr[0])
    assert max_abs<=cfg["export_action_absolute_tolerance"],max_abs
    trace=np.asarray(frames)
    done=np.flatnonzero(trace[:,6]>0)
    stop=int(done[0]+1) if len(done) else 1000
    input_rows,output_rows,native_rows=zip(*obs_checks,strict=True)
    np.savez_compressed(out/"comparison.npz",obs=np.stack(input_rows),exported=np.stack(output_rows),
                        native=np.stack(native_rows),rollout=trace,mean=restored.obs_mean.numpy(),
                        std=restored.obs_std.numpy(),default_pose=restored.default_pose.numpy())
    write_json(out/"verification.json",dict(test_seed=case_seed,controls_executed=len(trace),
               first_termination=None if len(done)==0 else stop,complete_replay=len(done)==0,
               tracking_rmse_v=float(np.sqrt(np.square(trace[:stop,0]-.8).mean())),
               compared_real_observations=len(obs_checks)+len(initial),max_abs_error=max_abs,
               tolerance=cfg["export_action_absolute_tolerance"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weight",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--case-seed",type=int,default=590001)
    args=p.parse_args()
    export(args.weight,args.output,args.case_seed)

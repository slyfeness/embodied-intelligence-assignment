"""Replay frozen Go1 pairs, storing complete first-episode measurement traces."""
import argparse
import json
import os
from pathlib import Path

import jax
import numpy as np
import torch
import warp
from mujoco_playground._src.wrapper_torch import _jax_to_torch, _torch_to_jax

from eval.metrics import METRIC_FIELDS, summarize
from eval.model import load_actor, policy_input
from eval.simulation import Simulator
from go1study.project import ROOT, config, digest, load_json, write_json
from tools.v7_capability import check_pairs, write_rows

SEEDS = (11011, 11022, 11033, 11044, 11055)
V6 = ROOT.parent / "v6-20261209"

EXTRA = tuple(f"feet_contact_{i}" for i in range(4)) + tuple(f"action_{i}" for i in range(12))
PHYSICS = ("geom_friction", "body_ipos", "body_mass", "qpos0", "dof_frictionloss", "dof_armature")


def replay(checkpoint, cases, out, trace=True, smoke=False):
    settings = config()
    digest_before = digest(checkpoint)
    warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    sim = Simulator(settings,"S2",cases)
    actor = load_actor(checkpoint).requires_grad_(False)
    ticks = []
    horizon = 20 if smoke else sim.env._config.episode_length
    with torch.inference_mode():
        for _ in range(horizon):
            action = actor.act_inference(policy_input(_jax_to_torch(sim.state.obs["state"]))).clamp(-1,1)
            sim.state, packet = sim.advance(sim.models,sim.state,_torch_to_jax(action))
            contact = _jax_to_torch(sim.state.info["last_contact"]).to(action.dtype)
            ticks.append(torch.cat((_jax_to_torch(packet),contact,action),dim=1))
    raw = torch.stack(ticks).cpu().numpy()
    assert raw.shape == (horizon,len(cases),len(METRIC_FIELDS)+len(EXTRA))
    # Use inherited metrics to identify the end of the first valid episode.
    rows, _ = summarize(raw[:,:,:len(METRIC_FIELDS)], cases, settings, "S2", sim.env.dt, nonfinite_as_failure=True)
    diagnostics, steps = [], []
    for i, (case,row) in enumerate(zip(cases,rows,strict=True)):
        seen = {k:np.asarray(getattr(sim.models,k)[i]) for k in PHYSICS}
        if i == 0:
            model_fields = {k:np.empty((len(cases),*v.shape),dtype=v.dtype) for k,v in seen.items()}
        for k,v in seen.items():
            model_fields[k][i] = v
        n=row["steps"]
        prefix=raw[:n,i]
        errvec=prefix[:,3:5]-case["command"][:2]
        error=np.linalg.norm(errvec,axis=1)
        angles=np.rad2deg(prefix[:,5:7])
        velocity=error<settings["evaluation"]["stable_velocity_error"]
        attitude=(np.abs(angles)<settings["evaluation"]["stable_attitude_deg"]).all(1)
        stable=velocity&attitude
        start,end=row["push_start_tick"],row["push_end_tick"]
        window_end = end + round(settings["evaluation"]["recovery_horizon_s"]/sim.env.dt)
        window=slice(end,min(window_end,n))
        best=count=0
        for tick in stable[window]:
            count=count+1 if tick else 0
            best=max(best,count)
        feet = prefix[:,len(METRIC_FIELDS):len(METRIC_FIELDS)+4].astype(bool)
        foot_periods=[]
        for leg in range(4):
            onsets = np.flatnonzero((~feet[:-1,leg]) & feet[1:,leg])
            foot_periods.append(float(np.diff(onsets).mean()*sim.env.dt) if len(onsets)>1 else None)
        stop=("NUMERICAL" if row["numerical_failure_before_valid_end"] else
              "FALL" if row["failed"] else ("SMOKE_HORIZON" if smoke else "HORIZON"))
        recovered= row["recovered"] if case["a"] else row["virtual_stable"]
        diagnostics.append(dict(
            episode=case["episode"],pair_id=case["pair_id"],speed_bin=case["speed_bin"],amplitude=case["a"],
            steps=n,stop=stop,start_tick=start,end_tick=end,recovered=recovered,recovered_tick=row["recovered_tick"],
            full_horizon_rmse=row["fixed_horizon_rmse"],velocity_bias_x=np.mean(errvec[:,0]) if n else None,
            velocity_bias_y=np.mean(errvec[:,1]) if n else None,velocity_error_sd=np.std(error) if n else None,
            window_mean_error=np.mean(error[window]) if n>end else None,window_longest_stable_s=best*sim.env.dt,
            window_velocity_only_violations=int((~velocity[window]&attitude[window]).sum()),
            window_attitude_only_violations=int((velocity[window]&~attitude[window]).sum()),
            window_both_violations=int((~velocity[window]&~attitude[window]).sum()),
            window_observed_steps=len(stable[window]),foot_periods_s=json.dumps(foot_periods)))
        steps.append(n)
    pair_models = {}
    for i,case in enumerate(cases):
        key=case["pair_id"]
        fingerprint = tuple(v[i].tobytes() for v in model_fields.values())
        if key in pair_models:
            assert pair_models[key] == fingerprint, key
        pair_models[key] = fingerprint
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/"episodes.csv",rows)
    write_rows(out/"diagnostics.csv",diagnostics)
    write_json(out/"cases.json",cases)
    if trace:
        # Ignore values after the first stop, but retain source termination in episodes.csv.
        for j,n in enumerate(steps):
            raw[n:,j]=np.nan
        np.savez_compressed(out/"control_steps.npz",packet=raw,steps=np.asarray(steps),fields=METRIC_FIELDS+EXTRA,
                            targets=np.asarray([r["command"][:2] for r in cases]),**model_fields)
    assert digest(checkpoint)==digest_before
    files=["episodes.csv","diagnostics.csv","cases.json"]
    if trace:
        files.append("control_steps.npz")
    write_json(out/"receipt.json",dict(checkpoint_sha256=digest_before,checkpoint=str(checkpoint),episodes=len(cases),
        dt=sim.env.dt,backend=sim.env._config.impl,smoke=smoke,optimizer_updates=0,
        sha256={name:digest(out/name) for name in files}))
    print(out,len(cases),"verified",flush=True)


def freeze():
    source = V6 / "release_work/repo/v6/configs/v6_formal_manifest.json"
    original=load_json(source)["flat"]["cases"]
    _,pairs=check_pairs(original)
    selected=sorted((key,dose) for key,dose in pairs.items() if key[0]==2)
    needed = (0.,.6,3.,4.5,6.)
    cases=[dose[a] for a in needed for _,dose in selected]
    repeated=[dose[a] for a in (0.,6.) for _,dose in selected[:4]]
    out=ROOT/"configs/v7_replay_manifest.json"
    doc={"v6_manifest_sha256":digest(source),"cases":cases,"repeated":repeated}
    if out.exists():
        assert load_json(out)==doc
    else:
        write_json(out,doc)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","smoke","replay","qualify","baseline","control"))
    p.add_argument("--seed",type=int)
    p.add_argument("--label")
    p.add_argument("--update",type=int)
    a=p.parse_args()
    if a.mode=="freeze":
        freeze()
        return
    if a.mode in ("smoke","replay"):
        assert a.seed in SEEDS
        checkpoint=V6/"logs/base"/str(a.seed)/"final.pt"
        assert digest(checkpoint)==load_json(checkpoint.parent/"receipt.json")["checkpoint_sha256"]
        manifest=load_json(ROOT/"configs/v7_replay_manifest.json")
        cases=manifest["cases"]
        dst=ROOT/"results"/("smoke_replay" if a.mode=="smoke" else "paired_replay")/str(a.seed)
        replay(checkpoint,cases[:2] if a.mode=="smoke" else cases,dst,smoke=a.mode=="smoke")
        if a.mode=="replay":
            for repeat in ("a","b"):
                replay(checkpoint,manifest["repeated"],dst/f"repeat_{repeat}")
    else:
        if a.mode in ("qualify","baseline"):
            checkpoint = ((ROOT.parent/"v2-20261207/logs/dev/track2_base850_half_lr"/str(a.seed)/"final.pt")
                          if a.seed in (9021,9022) else V6/"logs/base"/str(a.seed)/"final.pt")
            if a.mode=="qualify":
                name=ROOT/"results/development_qualification"/str(a.seed)
            else:
                name=ROOT/"results/shared_initial_probes"/str(a.seed)/"development_evaluation"
                if (name/"receipt.json").exists():
                    proof=load_json(name/"receipt.json")
                    assert proof["checkpoint_sha256"]==digest(checkpoint)
                    assert all(digest(name/k)==v for k,v in proof["sha256"].items())
                    return
        else:
            checkpoint=ROOT/"logs/diagnostic"/a.label/str(a.seed)/f"update_{a.update:04d}.pt"
            name=ROOT/"results/controlled_training"/a.label/f"{a.update:04d}"
        if a.mode=="control" and a.update==0:
            from shutil import copy2
            from tools.v6_probe import tensor_digest
            shared=ROOT/"results/shared_initial_probes"/str(a.seed)/"development_evaluation"
            proof=load_json(shared/"receipt.json")
            src=Path(proof["checkpoint"])
            assert digest(src)==proof["checkpoint_sha256"]
            state=lambda f:torch.load(f,map_location="cpu",weights_only=False)["model_state_dict"]
            assert tensor_digest(state(src))==tensor_digest(state(checkpoint))
            assert all(digest(shared/k)==v for k,v in proof["sha256"].items())
            name.mkdir(parents=True,exist_ok=True)
            for fname in proof["sha256"]:
                copy2(shared/fname,name/fname)
            write_json(name/"receipt.json",proof|dict(checkpoint_sha256=digest(checkpoint),checkpoint=str(checkpoint),
                shared_source_checkpoint_sha256=digest(src),reused_evaluation_receipt_sha256=digest(shared/"receipt.json")))
            return
        cases=load_json(ROOT/"configs/v7_development_manifest.json")["flat"]["cases"]
        if a.mode=="qualify":
            cases=[c for c in cases if not c["a"]]
        replay(checkpoint,cases,name,trace=False)


if __name__=="__main__":
    main()

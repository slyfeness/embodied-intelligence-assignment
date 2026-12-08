"""Use the pinned MuJoCo evaluator for V3's paired cases and checkpoints."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
import warp

from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import EvaluationGo1, Simulator, make_cases
from go1study.project import ROOT, config, digest, load_json, write_json
from tools.v2_grid import run_grid

V2 = Path(os.environ.get("V3_V2_SOURCE", ROOT.parent / "v2-20261207"))
SPEC = ROOT / "configs/v3.json"
VARIANT = "track2_base850_half_lr"


def frozen_manifest(cohort):
    spec = load_json(SPEC)
    if cohort == "v2":
        path = ROOT / "configs/eval_manifest_v2.json"
        assert digest(path) == spec["v2_manifest_sha256"]
        return path
    path = ROOT / "configs" / f"eval_manifest_v3_{cohort}.json"
    if not path.exists():
        settings = config()
        n = spec["cases_per_cell"]
        # Case generation only reads the native MjModel, with no physics rollout.
        env = EvaluationGo1(dict(settings,sim_impl="jax"), "S2", 3*n)
        paired = make_cases(settings, env, {}, "S2", 3*n, spec["evaluation_seeds"][cohort])
        cases=[]
        amplitudes=spec["amplitudes"] if cohort=="diagnostic" else spec["qualification_amplitudes"]
        for amplitude in amplitudes:
            for i, item in enumerate(paired):
                cases.append(dict(item, episode=len(cases), pair_id=f"{cohort}-{i:03d}", a=amplitude))
        for amplitude in amplitudes:
            for band in range(3):
                group=[c for c in cases if c["speed_bin"]==band and c["a"]==amplitude]
                assert len(group)==n and sum(c["direction"][1]>0 for c in group)==n//2
        write_json(path, {"cohort":cohort, "spec_sha256":digest(SPEC), "study_sha256":digest(ROOT/"configs/study.json"),
                          "seed":spec["evaluation_seeds"][cohort], "flat":{"cases":cases}})
    manifest=load_json(path)
    assert manifest["spec_sha256"]==digest(SPEC) and manifest["study_sha256"]==digest(ROOT/"configs/study.json")
    return path


def base_path(seed):
    spec=load_json(SPEC)
    if seed in spec["development_seeds"]:
        directory=V2/"logs/dev"/VARIANT/str(seed)
    elif seed in spec["retrospective_seeds"]:
        directory=V2/"logs/base"/str(seed)
    elif seed in spec["holdout_training_seeds"]:
        directory=ROOT/"logs/base"/str(seed)
    else:
        raise ValueError(seed)
    p=directory/"final.pt"
    assert digest(p)==load_json(directory/"receipt.json")["checkpoint_sha256"]
    return p


def store_rows(rows, path):
    with path.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    path=frozen_manifest(args.cohort)
    settings=config()
    cases=load_json(path)["flat"]["cases"]
    if args.exploration:
        cases=[c for c in cases if c["a"]==0.0]
    if args.smoke:
        cases=cases[:3]
    sim=Simulator(settings,"S2",cases)
    initial=sim.state
    folder=ROOT/"results"/("smoke" if args.smoke else args.cohort)/args.group/str(args.seed)
    folder.mkdir(parents=True,exist_ok=True)
    if args.group=="BASE" or args.exploration:
        shots=[("deterministic", base_path(args.seed), None)]
        if args.exploration:
            action_seed=load_json(SPEC)["action_evaluation_seed_offset"]+args.seed
            shots.append(("sampled", shots[0][1], action_seed))
    else:
        location=ROOT/"logs"/("smoke" if args.smoke else "diagnostic")/args.group/str(args.seed)
        ledger=load_json(location/"receipt.json")
        shots=[(str(i),location/f"update_{i:04d}.pt",None) for i in args.updates]
        assert all(digest(checkpoint)==ledger["checkpoint_hashes"][label] for label,checkpoint,_ in shots)
    for label, checkpoint, action_seed in shots:
        stem=folder/(f"{label}_trace" if args.trace_episode is not None else label)
        sig=digest(checkpoint)
        if stem.with_suffix(".json").exists():
            prior=load_json(stem.with_suffix(".json"))
            assert prior["checkpoint_sha256"]==sig and prior["manifest_sha256"]==digest(path)
            continue
        actor=load_actor(checkpoint)
        trace=args.trace_episode is not None
        trace_idx=next((i for i,c in enumerate(cases) if c["episode"]==args.trace_episode),0)
        if trace:
            assert cases[trace_idx]["episode"]==args.trace_episode
        sim.state=initial
        metrics,states,timing=sim.simulate(actor,trace=trace,horizon=40 if args.smoke else None,
                                          trace_case=trace_idx,action_seed=action_seed,audit_actions=args.exploration)
        rows,_=summarize(metrics,cases,settings,"S2",sim.env.dt)
        store_rows(rows,stem.with_suffix(".csv"))
        if trace:
            for field in ("qpos","qvel","ctrl","xfrc_applied","mocap_pos","mocap_quat"):
                states[field]=states[field][:rows[trace_idx]["steps"]]
            np.savez_compressed(stem.with_suffix(".npz"),**states)
        standard=actor.std if hasattr(actor,"std") else actor.log_std.exp()
        write_json(stem.with_suffix(".json"),{"checkpoint":str(checkpoint),"checkpoint_sha256":sig,"manifest_sha256":digest(path),
                   "group":args.group,"seed":args.seed,"evaluation":label,"rows":len(rows),
                   "std":standard.detach().cpu().tolist(),"trace_episode":args.trace_episode,**timing})
        print(args.cohort,args.group,args.seed,label,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cohort",choices=("v2","diagnostic","selection","holdout"),default="diagnostic")
    p.add_argument("--group",default="BASE")
    p.add_argument("--seed",type=int)
    p.add_argument("--exploration",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--trace-episode",type=int)
    p.add_argument("--updates",nargs="+",type=int)
    p.add_argument("--grid",choices=("exploration","core","specified"))
    p.add_argument("--groups",nargs="+")
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--label")
    a=p.parse_args()
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    if a.grid:
        spec=load_json(SPEC)
        if a.grid=="exploration":
            tasks=[(str(s),"tools.v3_eval",["--exploration","--cohort","v2","--seed",str(s)]) for s in spec["retrospective_seeds"]]
        else:
            cohort="diagnostic" if a.grid=="core" else a.cohort
            frozen_manifest(cohort)
            groups=list(spec["conditions"]) if a.grid=="core" else a.groups
            seeds=spec["development_seeds"] if a.grid=="core" else a.seeds
            updates=list(map(str,a.updates or spec["updates"]))
            if not groups or not seeds:
                p.error("specified grid needs groups and seeds")
            tasks=[(f"{g}-{s}","tools.v3_eval",["--cohort",cohort,"--group",g,"--seed",str(s),"--updates",*updates])
                   for s in seeds for g in groups]
        run_grid("V3-"+(a.label or a.grid)+"-eval",tasks)
        return
    if a.seed is None:
        p.error("--seed is required for a single run")
    run(a)


if __name__=="__main__":
    main()

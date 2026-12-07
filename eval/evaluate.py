"""Paired Go1 evaluation for frozen V1 and V2 checkpoints."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import warp

from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import EvaluationGo1, Simulator, make_cases
from go1study.project import ROOT, config, digest, load_json, write_json

V1 = ROOT.parent
SETTINGS = ROOT / "configs/v2.json"


def manifest_for(seed, settings, spec):
    reps = spec["cases_per_cell"]
    assert reps % 2 == 0
    flat_env = EvaluationGo1(settings, "S2", reps * 3)
    base = make_cases(settings, flat_env, {}, "S2", reps * 3, seed)
    cases = []
    for a in spec["amplitudes"]:
        for key, case in enumerate(base):
            cases.append(dict(case, episode=len(cases), pair_id=f"flat-{key:03}", a=a))
    for band in range(3):
        for a in spec["amplitudes"]:
            selected = [row for row in cases if row["a"]==a and row["speed_bin"]==band]
            assert len(selected)==reps and sum(row["direction"][1]>0 for row in selected)==reps//2
    for key, case in enumerate(base):
        siblings = [row for row in cases if row["pair_id"]==f"flat-{key:03}"]
        assert all({k:v for k,v in s.items() if k not in ("a","episode","pair_id")}==case_without_episode(case) for s in siblings)
    rough = spec["rough_layout"]
    rough_env = EvaluationGo1(settings,"S3",reps,rough["terrain_scale"])
    ood_env = EvaluationGo1(settings,"S4",3*reps)
    nominal = float(ood_env.mj_model.body_mass[ood_env._torso_body_id])
    # The upstream randomizer first scales all masses and then adds +/- 1 kg to the torso.
    upper=1.1*nominal + 1.0
    layout={"torso_nominal_kg":nominal,"training_torso_max_kg":upper,
            "ood_torso_kg":nominal+settings["evaluation"]["ood_torso_added_mass"],
            "training_friction_min":.4,"test_friction":settings["evaluation"]["ood_friction"]}
    if layout["ood_torso_kg"] <= upper:
        raise ValueError(f"S4 mass still in training support {layout}")
    return {"seed":seed,"spec_sha256":digest(SETTINGS),
            "flat":{"layout":{},"cases":cases},
            "rough":{"layout":rough,"cases":make_cases(settings,rough_env,rough,"S3",reps,seed+1)},
            "ood":{"layout":layout,"cases":make_cases(settings,ood_env,layout,"S4",3*reps,seed+2)}}


def case_without_episode(case):
    return {k:v for k,v in case.items() if k not in ("a","episode")}


def freeze_manifests(settings, spec):
    for name in ("eval","dev_eval","gate_eval"):
        path=ROOT/"configs"/f"{name}_manifest_v2.json"
        if path.exists():
            continue
        obj=manifest_for(spec[f"{name}_seed"],settings,spec)
        obj["study_sha256"]=digest(ROOT/"configs/study.json")
        write_json(path,obj)
        print(f"Frozen {name}: {digest(path)}", flush=True)


def checkpoint_path(args):
    if args.phase=="v1":
        return V1/"logs/train"/args.group/str(args.seed)/"final.pt"
    if args.phase=="dev":
        return ROOT/"logs/dev"/args.variant/str(args.seed)/"final.pt"
    if args.phase=="base":
        return ROOT/"logs/base"/str(args.seed)/"final.pt"
    path=ROOT/"logs/push"/args.group/str(args.seed)
    return path/(f"model_{args.progress_update}.pt" if args.progress_update else "final.pt")


def destination_key(args):
    label=args.variant if args.phase=="dev" else args.group
    return ROOT/"results"/("smoke_v2" if args.smoke else args.phase)/f"{label}_{args.seed}"


def run(args, settings):
    checkpoint=checkpoint_path(args)
    prefix=destination_key(args)
    if args.progress_update:
        assert args.phase=="push" and args.scenario==["flat"] and not args.smoke
        prefix=ROOT/"results/efficiency"/f"{args.group}_{args.seed}_{args.progress_update}"
    if args.diagnostic_rough_iterations:
        assert args.phase=="dev" and args.scenario==["rough"] and not args.smoke
        settings["rough_iterations_override"]=args.diagnostic_rough_iterations
        suffix=f"_ccd{args.diagnostic_rough_iterations}"
        if args.rough_backend:
            settings["rough_backend_override"]=args.rough_backend
            suffix+=f"_{args.rough_backend}_{args.diagnostic_repeat}"
        if args.rough_solver_iterations:
            settings["rough_solver_iterations_override"]=args.rough_solver_iterations
            suffix+=f"_solver{args.rough_solver_iterations}"
        prefix=prefix.with_name(prefix.name+suffix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    key={"dev":"dev_eval","base":"gate_eval"}.get(args.phase,"eval")
    path=ROOT/"configs"/f"{key}_manifest_v2.json"
    source=load_json(path)
    assert source["spec_sha256"]==digest(SETTINGS) and source["study_sha256"]==digest(ROOT/"configs/study.json")
    config_sha=digest(path)
    scenarios={"flat":"S2","normal":"S1","rough":"S3","ood":"S4"}
    actor=load_actor(checkpoint,device=args.device)
    for scenario in args.scenario:
        task=source["flat" if scenario=="normal" else scenario]
        cases=task["cases"]
        if scenario=="normal":
            cases=[r for r in cases if r["a"]==0]
        if args.progress_update:
            cases=[r for r in cases if r["a"]==1.5]
        if args.smoke:
            cases=[c for c in cases if c.get("speed_bin")==0][:2]
        model_sha=digest(checkpoint)
        output=prefix.with_name(prefix.name+"_"+scenario)
        receipt=output.with_suffix(".json")
        if receipt.exists():
            previous=load_json(receipt)
            if previous["manifest_sha256"]==config_sha and previous["checkpoint_sha256"]==model_sha and previous["rows"]==len(cases):
                continue
            raise RuntimeError(f"Conflicting run {receipt}")
        trace=args.trace and scenario in ("flat","rough")
        trace_idx=0
        if trace and scenario=="flat":
            trace_idx=next(i for i,c in enumerate(cases) if c["a"]==1.5 and c["speed_bin"]==1)
        sim=Simulator(settings,scenarios[scenario],cases,task["layout"].get("terrain_scale",1.0))
        metrics,states,timing=sim.simulate(actor,trace=trace,horizon=40 if args.smoke else None,trace_case=trace_idx)
        rows,_=summarize(metrics,cases,settings,scenarios[scenario],sim.env.dt)
        csvfile=output.with_suffix(".csv")
        with csvfile.open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        trace_path=None
        if states is not None:
            trace_path=output.with_suffix(".npz")
            for k in ("qpos","qvel","ctrl","xfrc_applied","mocap_pos","mocap_quat"):
                states[k]=states[k][:rows[trace_idx]["steps"]]
            np.savez_compressed(trace_path,**states)
        write_json(receipt,{
            "phase":args.phase,"group":args.group,"seed":args.seed,"variant":args.variant,
            "scenario":scenario,"checkpoint_sha256":model_sha,"manifest_sha256":config_sha,
            "rows":len(rows),"rough_iterations":int(sim.env.mj_model.opt.ccd_iterations) if scenario=="rough" else None,
            "rough_solver_iterations":int(sim.env.mj_model.opt.iterations) if scenario=="rough" else None,
            "physics_sha256":digest(ROOT/"configs/eval_physics.json") if scenario=="rough" else None,
            "rough_workspace":int(sim.env._config.njmax) if scenario=="rough" else None,
            "backend":sim.env._config.impl,"device":args.device, "trace":str(trace_path.relative_to(ROOT)) if trace_path else None,
            "trace_case":cases[trace_idx] if trace else None,**timing})
        print(f"{args.phase} {args.group}/{args.seed} {scenario} n={len(rows)} eval_s={timing['evaluation_seconds']:.2f}",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--phase",choices=("v1","dev","base","push"),default="v1")
    parser.add_argument("--group",default="BASE")
    parser.add_argument("--seed",type=int,default=101)
    parser.add_argument("--variant",default="original")
    parser.add_argument("--scenario",nargs="+",choices=("flat","normal","rough","ood"),default=["flat"])
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--trace",action="store_true")
    parser.add_argument("--diagnostic-rough-iterations",type=int)
    parser.add_argument("--progress-update",type=int,choices=(250,500,750))
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cuda:0")
    parser.add_argument("--rough-backend",choices=("jax","warp"))
    parser.add_argument("--rough-solver-iterations",type=int)
    parser.add_argument("--diagnostic-repeat",choices=("a","b"),default="a")
    args=parser.parse_args()
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    settings=config()
    if args.freeze:
        freeze_manifests(settings,load_json(SETTINGS))
    else:
        run(args,settings)


if __name__=="__main__":
    main()

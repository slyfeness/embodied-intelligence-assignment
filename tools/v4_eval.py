"""Frozen Go1 V4 evaluation cohorts on the inherited simulator and metric code."""
import argparse
import os

import numpy as np
import warp

from eval.evaluate import manifest_for
from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import Simulator
from go1study.project import ROOT, config, digest, load_json, write_json
from tools.v3_eval import store_rows

SPEC=ROOT/"configs/v4.json"
V4=ROOT/"configs"
SCENARIOS={"flat":"S2","rough":"S3","ood":"S4"}


def freeze():
    v4=load_json(SPEC)
    v2=load_json(V4/"v2.json")
    spec=v2|{"cases_per_cell":v4["per_cell"],"amplitudes":v4["amplitudes"]}
    settings=config()|{"sim_impl":"jax"}
    result={}
    for cohort,seed in (("base",v4["base_gate_eval_seed"]),("formal",v4["formal_flat_eval_seed"])):
        path=V4/f"v4_{cohort}_manifest.json"
        if not path.exists():
            data=manifest_for(seed,settings,spec)
            data["study_sha256"]=digest(V4/"study.json")
            data["v4_spec_sha256"]=digest(SPEC)
            data["cohort"]=cohort
            if cohort=="base":
                data={"flat":{"cases":[c for c in data["flat"]["cases"] if c["a"]==0]},
                      **{k:v for k,v in data.items() if k not in ("flat","rough","ood")}}
            else:
                layout=data["ood"]["layout"]
                assert layout["ood_torso_kg"]>layout["training_torso_max_kg"]
                assert layout["test_friction"]<layout["training_friction_min"]
                assert {k:len(data[k]["cases"]) for k in SCENARIOS}==v4["formal_case_budget"]
            write_json(path,data)
        data=load_json(path)
        assert data["v4_spec_sha256"]==digest(SPEC) and data["seed"]==seed
        result[cohort]={"seed":seed,"sha256":digest(path),"path":path.name,
                        "case_counts":{k:len(data[k]["cases"]) for k in SCENARIOS if k in data}}
    prior=ROOT/"results/v4_manifests.json"
    if prior.exists():
        assert load_json(prior)==result
    else:
        write_json(prior,result)


def freeze_source(cohort):
    if cohort=="dev":
        path=V4/"eval_manifest_v3_selection.json"
        expected=load_json(SPEC)["dev_manifest_sha256"]
    else:
        ref=load_json(ROOT/"results/v4_manifests.json")[cohort]
        path=V4/ref["path"]
        expected=ref["sha256"]
    assert digest(path)==expected
    return path


def destinations(cohort, label, seed, budget):
    if label=="BASE":
        folder=ROOT/"logs/base"/str(seed)
        receipt=load_json(folder/"receipt.json")
        return [(budget["base_updates"],folder/"final.pt",receipt["checkpoint_sha256"])]
    folder=ROOT/"logs/diagnostic"/label/str(seed)
    receipt=load_json(folder/"receipt.json")
    updates=budget["checkpoints"] if cohort in ("dev","base") else [budget["stage2_updates"]]
    return [(n,folder/f"update_{n:04d}.pt",receipt["checkpoint_hashes"][str(n)]) for n in updates]


def run(args,*, namespace="v4", frozen_cases=None, budget_overrides=None):
    if args.cohort=="formal" and namespace=="v4":
        assert args.seed in load_json(ROOT/"results/v4_base_gate.json")["eligible"]
        assert load_json(ROOT/"results/v4_stable.json")["passed"]
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    budget=load_json(SPEC) | (budget_overrides or {})
    cases_path=freeze_source(args.cohort) if frozen_cases is None else frozen_cases
    cases_doc=load_json(cases_path)
    settings=config()
    out=ROOT/"results"/namespace/args.cohort/args.label/str(args.seed)
    if args.repeat:
        out=out/f"repeated_{args.repeat}"
    out.mkdir(parents=True,exist_ok=True)
    scenarios=[args.scenario]
    if args.extras:
        assert args.cohort=="formal" and args.scenario=="flat"
        scenarios.append("ood")
    original=destinations(args.cohort,args.label,args.seed,budget)
    if args.repeat:
        original=[original[0]]
    for scenario in scenarios:
        items=cases_doc[scenario]["cases"]
        fallback=[r for r in items if r["a"]==0]
        sims={}
        for update,ck,sha in original:
            assert digest(ck)==sha
            normal_only=(args.cohort=="dev" and update not in budget["dev_force_checkpoints"])
            data=fallback if normal_only else items
            name=out/f"{update:04d}_{scenario}"
            receipt_path=name.with_suffix(".json")
            sig=digest(cases_path)
            if receipt_path.exists():
                row=load_json(receipt_path)
                assert row["rows"]==len(data) and row["checkpoint_sha256"]==sha and row["manifest_sha256"]==sig
                assert row["rows_sha256"]==digest(name.with_suffix(".csv"))
                continue
            if normal_only not in sims:
                sim=Simulator(settings,SCENARIOS[scenario],data,cases_doc[scenario].get("layout",{}).get("terrain_scale",1))
                sims[normal_only]=(sim,sim.state)
            sim,initial=sims[normal_only]
            sim.state=initial
            model=load_actor(ck,device="cpu" if scenario=="rough" else "cuda:0")
            trace=args.trace and scenario=="flat" and (
                args.cohort=="formal" or namespace in ("v5","v6") and args.cohort=="dev" and update==budget["stage2_updates"])
            trace_idx=next((i for i,c in enumerate(data) if c["a"]==4.5 and c["speed_bin"]==2),0)
            metrics,states,timing=sim.simulate(model,trace=trace,trace_case=trace_idx)
            rows,_=summarize(metrics,data,settings,SCENARIOS[scenario],sim.env.dt,nonfinite_as_failure=namespace in ("v5","v6"))
            for r,c in zip(rows,data):
                r["planned_push_duration_s"]=c["duration"] if r["scheduled_push"] else 0
            for row,stream,case in zip(rows,metrics.swapaxes(0,1),data,strict=True):
                sampled=np.linalg.norm(stream[:row["steps"],9:12],axis=1)>settings["course"]["force_epsilon"]
                row["actual_force_sample_count"]=int(sampled.sum())
                row["actual_force_duration_s"]=sim.env.dt*int(sampled.sum())
                if namespace in ("v5","v6"):
                    end=row["push_end_tick"]
                    tick=row["recovered_tick"]
                    row["recovery_time_s"]=None if not row["scheduled_push"] or tick is None else sim.env.dt*(tick-end)
                    row["post_push_fixed_window_rmse"]=None
                    if row["scheduled_push"]:
                        span=round(settings["evaluation"]["recovery_horizon_s"]/sim.env.dt)
                        actual=stream[end:min(end+span,row["steps"]),3:5] if row["steps"]>end else stream[0:0,3:5]
                        target=case["command"][:2]
                        squared=np.square(actual-np.asarray(target)).sum()
                        missing=span-len(actual)
                        row["post_push_fixed_window_rmse"]=float(np.sqrt((squared+missing*row["failure_error_penalty"]**2)/span))
            if states is not None:
                for field in ("qpos","qvel","ctrl","xfrc_applied","mocap_pos","mocap_quat"):
                    states[field]=states[field][:rows[trace_idx]["steps"]]
                np.savez_compressed(name.with_suffix(".npz"),**states)
            dest=name.with_suffix(".csv")
            store_rows(rows,dest)
            write_json(receipt_path,{"rows":len(data),"checkpoint_sha256":sha,"manifest_sha256":sig,"rows_sha256":digest(dest),
                                    "native_backend":sim.env._config.impl,"dt":sim.env.dt,
                                    "trace_case":data[trace_idx] if states is not None else None,
                                                                        "nonfinite_evaluation_episodes":sum(bool(r.get("numerical_failure_before_valid_end")) for r in rows),
                                    "rough_physics_sha256":digest(V4/"eval_physics.json") if scenario=="rough" else None,**timing})
            print(args.cohort,args.label,args.seed,update,scenario,len(data),round(timing["evaluation_seconds"],2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--cohort",choices=("dev","base","formal"))
    parser.add_argument("--label")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--scenario",choices=SCENARIOS,default="flat")
    parser.add_argument("--extras",action="store_true")
    parser.add_argument("--trace",action="store_true")
    parser.add_argument("--repeat",choices=("a","b"))
    args=parser.parse_args()
    if args.freeze:
        freeze()
    else:
        run(args)


if __name__=="__main__":
    main()

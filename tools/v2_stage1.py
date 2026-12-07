"""Train and qualify a common locomotion base before any formal disturbance run."""
import argparse
from pathlib import Path
from statistics import mean

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_grid import run_grid
from tools.v2_stats import dump,load_csv,summarize
from go1study.training import VARIANTS

CONFIG=ROOT/"configs/v2.json"


def task(phase,seed,variant="original",group="BASE",smoke=False):
    train=["--phase",phase,"--group",group,"--seed",str(seed),"--variant",variant]
    return (f"{group}-{seed}","go1study.training",train+(["--smoke"] if smoke else []))


def eval_task(phase,seed,variant="original"):
    return (f"BASE-{seed}","eval.evaluate",["--phase",phase,"--group","BASE","--seed",str(seed),
                                         "--variant",variant,"--scenario","normal"])


def qualification(phase,seeds,variant,thresholds):
    gated=[]
    manifest=ROOT/"configs"/("dev_eval_manifest_v2.json" if phase=="dev" else "gate_eval_manifest_v2.json")
    results=ROOT/"results"/phase
    sha=digest(manifest)
    for seed in seeds:
        path=results/f"{variant if phase=='dev' else 'BASE'}_{seed}_normal"
        receipt=load_json(path.with_suffix(".json"))
        source=ROOT/"logs"/phase
        source=source/variant if phase=="dev" else source
        original=load_json(source/str(seed)/"receipt.json")
        assert receipt["manifest_sha256"]==sha and receipt["checkpoint_sha256"]==original["checkpoint_sha256"]
        rows=load_csv(path.with_suffix(".csv"))
        for band in range(3):
            cases=[row for row in rows if int(row["speed_bin"])==band]
            assert len(cases)==20
            survival=mean(row["survived"]=="True" for row in cases)
            task_success=mean(row["task_success"]=="True" for row in cases)
            score=mean(float(row["tracking_reward_full_horizon"]) for row in cases)
            rmse=mean(float(row["fixed_horizon_rmse"]) for row in cases)
            vx=mean(float(row["mean_forward_speed"]) for row in cases)
            passed=(survival>=thresholds["survival_min"] and score>=thresholds["tracking_min"]
                    and rmse<=thresholds["rmse_max"])
            gated.append({"seed":seed,"band":band,"survival":survival,"task_success":task_success,
                          "tracking":score,"rmse":rmse,"mean_vx":vx,"passed":passed})
    dump(results/f"gate_{variant}.csv",gated)
    value={"all_passed":all(r["passed"] for r in gated),"phase":phase,
           "variant":variant,"thresholds":thresholds,"rows":gated,"manifest_sha256":sha}
    print(value,flush=True)
    return value


def smoke(seed):
    results=ROOT/"results"
    if not (results/"v2_gpu_regression.json").exists():
        run_grid("M3-regressions",[("environment","tools.v2_smoke",[])],1)
    for phase,group in (("base","BASE"),("push","B2")):
        run_grid("M3-smoke-"+phase,[task(phase,seed,group=group,smoke=True)],1)
    push=ROOT/"logs/smoke_v2/push/B2"/str(seed)
    receipt=load_json(push/"receipt.json")
    import json
    with (push/"course_updates.jsonl").open() as file:
        updates=[json.loads(line) for line in file]
    assert receipt["smoke"] and receipt["exposed_episodes"]>0
    assert any(r.get("decision",{}).get("acted",[False])[0] for r in updates if r.get("decision"))
    write_json(results/"M3_smoke_receipt.json",{"native_force":"passed","completed_episodes":receipt["completed_episodes"],
                "exposed_episodes":receipt["exposed_episodes"],"version":updates[-1]["version"],"updates":receipt["updates"]})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--develop",action="store_true")
    parser.add_argument("--formal",action="store_true")
    parser.add_argument("--start-variant",choices=tuple(VARIANTS),default="original")
    args=parser.parse_args()
    spec=load_json(CONFIG)
    if args.develop:
        prior=load_json(ROOT/"logs/queues/M1-v1-paired/receipt.json")
        assert len(prior["done"])==12 and not prior["failures"]
        if not (ROOT/"results/v1/coverage.json").exists():
            summarize("v1",("B0","B1","B2","B3"),(101,202,303),("flat",))
        assert load_json(ROOT/"results/v1/coverage.json")["models"]==12
        seeds=spec["development_seeds"]
        smoke(seeds[0])
        order=list(VARIANTS)
        for variant in order[order.index(args.start_variant):]:
            run_grid(f"M2-dev-{variant}-train",[task("dev",seed,variant) for seed in seeds])
            run_grid(f"M2-dev-{variant}-eval",[eval_task("dev",seed,variant) for seed in seeds])
            verdict=qualification("dev",seeds,variant,spec["base_gate"])
            if verdict["all_passed"]:
                base_budget=dict(spec["training"],updates=VARIANTS[variant].get("base_updates",spec["training"]["updates"]))
                freeze={"variant":variant,"weights":VARIANTS[variant],"budget":spec["training"],"base_budget":base_budget,
                        "gate":spec["base_gate"],"v2_spec_sha256":digest(CONFIG),
                        "development_receipt":verdict}
                path=ROOT/"configs/v2_training_frozen.json"
                if path.exists() and load_json(path)!=freeze:
                    raise RuntimeError("The formal configuration is already frozen")
                if not path.exists():
                    write_json(path,freeze)
                break
        else:
            raise RuntimeError("No tested common Stage 1 recipe satisfied the independent development gate")
    if args.formal:
        frozen=load_json(ROOT/"configs/v2_training_frozen.json")
        variant=frozen["variant"]
        seeds=spec["formal_seeds"]
        run_grid("M2-stage1-formal",[task("base",seed,variant) for seed in seeds])
        run_grid("M2-stage1-gate",[eval_task("base",seed,variant) for seed in seeds])
        result=qualification("base",seeds,variant,spec["base_gate"])
        result["checkpoint_sha256"]={str(s):load_json(ROOT/"logs/base"/str(s)/"receipt.json")["checkpoint_sha256"] for s in seeds}
        write_json(ROOT/"results/base_gate.json",result)
        if not result["all_passed"]:
            raise RuntimeError("At least one fixed-budget base checkpoint did not qualify. Do not start Stage 2.")


if __name__=="__main__":
    main()

"""Run stage-2 matched forks and one fixed physical benchmark."""
import argparse
import re
from statistics import mean

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_grid import run_grid
from tools.v2_stage1 import task
from tools.v2_stats import load_csv,summarize

GROUPS=("B0","B1","B2","B3")
PHYSICS=ROOT/"configs/eval_physics.json"


def warnings(label):
    pat=re.compile(r"overflow|opt.ccd_iterations|non-finite",re.I)
    queue=ROOT/"logs/queues"/label
    items=[]
    current=load_json(queue/"receipt.json")
    for task_record in current["done"]:
        p=ROOT/task_record["log"]
        occurrences=[line.strip() for line in p.read_text(errors="replace").splitlines() if pat.search(line)]
        if occurrences:
            items.append({"log":task_record["log"],"warnings":occurrences[:10],"count":len(occurrences)})
    return items


def validate_rough(spec,frozen):
    dest=ROOT/"results/rough_protocol.json"
    if dest.exists():
        x=load_json(dest)
        assert x["formal_physics_sha256"]==digest(PHYSICS) and x["validated"]
        return
    current=load_json(PHYSICS)["rough_ccd_iterations"]
    variant=frozen["variant"]
    # Test the actual designated evaluator, using independent development checkpoints.
    tests=[]
    for seed in spec["development_seeds"]:
        for cap in (current,2*current):
            flags=["--phase","dev","--group","BASE","--seed",str(seed),"--variant",variant,
                   "--scenario","rough","--diagnostic-rough-iterations",str(cap)]
            tests.append((f"{seed}-ccd{cap}","eval.evaluate",flags))
    run_grid("M4-rough-numerics",tests,1)
    alerts=warnings("M4-rough-numerics")
    pairs=[]
    for seed in spec["development_seeds"]:
        path=ROOT/"results/dev"
        x,y=(load_csv(path/f"{variant}_{seed}_ccd{cap}_rough.csv") for cap in (current,2*current))
        assert len(x)==len(y)==spec["cases_per_cell"]
        delta=sum(a["task_success"]!=b["task_success"] for a,b in zip(x,y))
        pairs.append({"seed":seed,"cases":len(x),"task_disagreements":delta,
                      "survival_disagreements":sum(a["survived"]!=b["survived"] for a,b in zip(x,y)),
                      "mean_abs_rmse_change":mean(abs(float(a["fixed_horizon_rmse"])-float(b["fixed_horizon_rmse"]))
                                                 for a,b in zip(x,y))})
    valid=not alerts and all(p["task_disagreements"]<=1 and p["survival_disagreements"]<=1 for p in pairs)
    receipt={"validated":valid,"iterations":[current,2*current],"pairs":pairs,"warnings":alerts,
             "formal_physics_sha256":digest(PHYSICS),"workspace_sha256":digest(ROOT/"configs/runtime_capacity.json")}
    if not valid:
        write_json(ROOT/"results/rough_protocol_unqualified.json",receipt)
        raise RuntimeError("Rough terrain diagnostic exceeds the prespecified numerical threshold")
    write_json(dest,receipt)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train-only",action="store_true")
    parser.add_argument("--evaluate-only",action="store_true")
    parser.add_argument("--summarize-only",action="store_true")
    parser.add_argument("--rough-job")
    args=parser.parse_args()
    spec=load_json(ROOT/"configs/v2.json")
    frozen=load_json(ROOT/"configs/v2_training_frozen.json")
    base=load_json(ROOT/"results/base_gate.json")
    assert base["all_passed"] and (ROOT/"results/M3_smoke_receipt.json").exists()
    seeds=spec["formal_seeds"]
    if args.summarize_only:
        protocol=load_json(ROOT/"results/rough_protocol.json")
        assert protocol["validated"] and protocol["formal_physics_sha256"]==digest(PHYSICS)
        if protocol.get("device")=="cpu":
            if args.rough_job is None:
                parser.error("--summarize-only requires --rough-job for CPU evaluation")
            logs=sorted((ROOT/"logs").glob(f"M4-rough-formal-{args.rough_job}_*.log"))
            assert len(logs)==len(seeds)*len(GROUPS)
            pattern=re.compile(r"overflow|opt.ccd_iterations|non-finite|FloatingPointError",re.I)
            alerts=[{"log":str(log.relative_to(ROOT)),"line":i} for log in logs
                    for i,line in enumerate(log.read_text().splitlines(),1) if pattern.search(line)]
            if alerts:
                write_json(ROOT/"results/formal_rough_numerical_issues.json",alerts)
                raise RuntimeError("Rough evaluation reported numerical warnings")
            receipts=[load_json(ROOT/f"results/push/{group}_{seed}_rough.json") for seed in seeds for group in GROUPS]
            write_json(ROOT/"results/rough_formal_receipt.json",
                       {"job":args.rough_job,"backend":"jax","device":"cpu","models":len(receipts),
                        "episodes":sum(item["rows"] for item in receipts),
                        "eval_seconds":sum(item["evaluation_seconds"] for item in receipts),
                        "logs":[str(log.relative_to(ROOT)) for log in logs],"warnings":alerts})
        summarize("push",GROUPS,seeds,("flat","rough","ood"))
        return
    if not args.evaluate_only:
        jobs=[task("push",seed,frozen["variant"],group) for seed in seeds for group in GROUPS]
        run_grid("M4-stage2-train",jobs)
    if args.train_only:
        return
    validate_rough(spec,frozen)
    for seed in seeds:
        for group in GROUPS:
            item=load_json(ROOT/"logs/push"/group/str(seed)/"receipt.json")
            assert item["init"]["checkpoint_sha256"]==base["checkpoint_sha256"][str(seed)]
    scenes=("flat","ood") if load_json(PHYSICS).get("device")=="cpu" else ("flat","rough","ood")
    tasks=[]
    for seed in seeds:
        for group in GROUPS:
            flags=["--phase","push","--group",group,"--seed",str(seed),"--scenario",*scenes]
            if seed==seeds[0] and group in ("B0","B2"):
                flags.append("--trace")
            tasks.append((f"{group}-{seed}","eval.evaluate",flags))
    run_grid("M4-stage2-eval",tasks)
    alerts=warnings("M4-stage2-eval")
    if alerts:
        write_json(ROOT/"results/formal_eval_numerical_issues.json",alerts)
        raise RuntimeError("Numerical diagnostics during evaluation require preserving the affected scene and uniform re-evaluation")
    if "rough" in scenes:
        summarize("push",GROUPS,seeds,("flat","rough","ood"))


if __name__=="__main__":
    main()

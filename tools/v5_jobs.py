"""Launch V5 model jobs using the existing resident Slurm allocation."""
import argparse
import os
import subprocess
import sys

from go1study.project import ROOT, load_json, write_json
from tools.v2_grid import run_grid


def model(label,seed,action):
    if action=="worker-base":
        source=ROOT/"logs/base"/str(seed)
        try:
            subprocess.run([sys.executable,"-m","go1study.training","--phase","base","--group","BASE","--seed",str(seed),
                            "--v5"],check=True)
        except subprocess.CalledProcessError:
            if not (source/"numerical_anomaly.json").is_file():
                raise
            return
        subprocess.run([sys.executable,"-m","tools.v5_eval","--cohort","base","--label","BASE",
                        "--seed",str(seed)],check=True)
        return
    cohort=action.removeprefix("worker-")
    plan=f"v5_{cohort}_plan.json"
    item=load_json(ROOT/"configs"/plan)["runs"][label]
    assert item["seed"]==seed
    source=ROOT/"logs/diagnostic"/label/str(seed)
    status=source/"v5_worker_status.json"
    try:
        subprocess.run([sys.executable,"-m","go1study.rootcause_updates","--v4-plan",plan,"--label",label],check=True)
    except subprocess.CalledProcessError as error:
        numerical=(source/"numerical_anomaly.json").is_file() and not (source/"receipt.json").is_file()
        write_json(status,{"status":"numerical_training_failure" if numerical else "training_error","return_code":error.returncode})
        if not numerical:
            raise
        return
    if cohort=="dev":
        trace=seed==load_json(ROOT/"configs/v5.json")["development_seeds"][0] and label.split("_")[0] in ("B1","B2")
        subprocess.run([sys.executable,"-m","tools.v5_eval","--cohort","dev","--label",label,"--seed",str(seed),
                        *(["--trace"] if trace else [])],check=True)
    write_json(status,{"status":"completed"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("calibration","dev","base","formal","test","rough",
                                          "worker-dev","worker-formal","worker-base"))
    parser.add_argument("--skip-smoke",action="store_true")
    parser.add_argument("--batch",default="all")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--label")
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    root=ROOT/"results"
    action=args.action
    if action.startswith("worker-"):
        model(args.label,args.seed,action)
        return
    if action=="calibration":
        seeds=load_json(ROOT/"configs/v5.json")["development_seeds"]
        jobs=[(f"{seed}-{policy}","tools.v5_calibrate",["--seed",str(seed),"--policy",policy])
              for seed in seeds for policy in ("stochastic","mean")]
        if not args.skip_smoke:
            name,module,settings=jobs[0]
            run_grid("V5-calibration-smoke",[(name,module,settings+["--smoke"])],slots=1)
        run_grid("V5-calibration",jobs,slots=1)
        return
    if action in ("test","rough"):
        terminal=load_json(root/"v5_formal_terminal.json")
        selected=[(r["label"],r["seed"]) for r in terminal["records"] if r["evaluable"]]
        if action=="rough":
            label,seed=selected[int(os.environ["SLURM_ARRAY_TASK_ID"])]
            env=dict(os.environ,MUJOCO_GL="disable")
            subprocess.run([sys.executable,"-m","tools.v5_eval","--cohort","formal","--label",label,
                            "--seed",str(seed),"--scenario","rough"],check=True,env=env)
            return
        trace=next((s for label,s in selected if label=="BASE" and (f"B1_{s}",s) in selected and (f"B2_{s}",s) in selected),None)
        jobs=[(f"{label}-{seed}","tools.v5_eval",["--cohort","formal","--label",label,"--seed",str(seed),"--extras",
                   *([] if seed!=trace or label not in ("BASE",f"B1_{seed}",f"B2_{seed}") else ["--trace"])])
              for label,seed in selected]
    else:
        assert load_json(ROOT/"configs/v5_course_locked.json")["passed"]
        if action in ("formal","base"):
            assert load_json(root/"v5_mechanism_gate.json")["passed"]
        if action=="base":
            rows=[("BASE",s) for s in load_json(root/"v5_seed_lock.json")["used"]
                  if not (root/"v5/base/BASE"/str(s)/"0850_flat.json").exists()]
        else:
            plan=load_json(ROOT/"configs"/f"v5_{action}_plan.json")["runs"]
            rows=[]
            for label,r in plan.items():
                seed=r["seed"]
                d=ROOT/"logs/diagnostic"/label/str(seed)
                status=d/"v5_worker_status.json"
                if status.is_file() and load_json(status)["status"] in ("completed","numerical_training_failure"):
                    continue
                rows.append((label,seed))
        jobs=[(f"{label}-{seed}","tools.v5_jobs",[f"worker-{action}","--label",label,"--seed",str(seed)]) for label,seed in rows]
    if args.limit:
        jobs=jobs[:args.limit]
    if jobs:
        run_grid(f"V5-{action}-{args.batch}",jobs,slots=2)
    else:
        print(f"No pending V5 {action} tasks",flush=True)


if __name__=="__main__":
    main()

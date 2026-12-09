"""Recompute directions, stationary agreement, and executed exposure from sealed records."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path

from train.run import dump, sha


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score(rows):
    count = len(rows)
    hits = sum(r["success"] == "True" for r in rows)
    falls = sum(r["stop"] == "FALL" for r in rows)
    numeric = sum(r["stop"] == "NUMERICAL" for r in rows)
    horizon = sum(r["stop"] == "HORIZON" for r in rows)
    return dict(cases=count, passed=hits, fall=falls, numerical=numeric, horizon=horizon,
                success_rate=hits/count, tracking_failure_with_survival=horizon-hits)


def run(source, out):
    config = json.loads((source/"configs/frozen.json").read_text())
    limits = config["evaluation"]["joint_rmse_thresholds"]
    root = source/"results/formal"
    groups = defaultdict(list)
    models = []
    exposure = []
    provenance = []
    for group in ("F","B","G","G-R"):
        for seed in (101,202,303):
            key=f"{group}_{seed}"
            result=root/key/"1000"
            for s in ("main","straight"):
                p=result/f"{s}.csv"
                digest=sha(p)
                receipt=json.loads(p.with_suffix(".json").read_text())
                assert digest==receipt["csv_sha256"]
                provenance.append(dict(file=str(p.relative_to(source)),sha256=digest))
            rows=read(result/"main.csv")
            straight=read(result/"straight.csv")
            assert len(rows)==720 and len(straight)==60
            actual = [r["success"]=="True" for r in rows]
            stationary = [abs(float(r["vx"]))<=limits[0] and abs(float(r["yaw"]))<=limits[1] for r in rows]
            strata = {
                "all":rows, "forward":[r for r in rows if float(r["vx"])>0],
                "backward":[r for r in rows if float(r["vx"])<0],
                "forward_0p5_to_1p5":[r for r in rows if .5<=float(r["vx"])<=1.5],
                "positive_straight":straight,
            }
            for name, cohort in strata.items():
                groups[group,name].extend(cohort)
            stats={name:score(cohort) for name,cohort in strata.items()}
            stats["straight_per_speed"]={v:score([r for r in straight if float(r["vx"])==v]) for v in (.4,.8,1.2)}
            stats["stationary"]={"agreement":sum(a==b for a,b in zip(actual,stationary,strict=True)),
                                  "both_pass":sum(a and b for a,b in zip(actual,stationary,strict=True)),
                                  "actual_only":sum(a and not b for a,b in zip(actual,stationary,strict=True)),
                                  "stationary_only":sum(b and not a for a,b in zip(actual,stationary,strict=True))}
            models.append(dict(model=key,**stats))
            run_dir=source/"logs/formal"/key
            acc=defaultdict(lambda:dict(assigned=0,completed=0,completed_full=0,falls=0,steps=0,
                                          boundary_active=0,boundary_positive_steps=0))
            def group_at(value):
                return "forward" if float(value)>0 else "backward" if float(value)<0 else "zero"
            def classify(value):
                return group_at(value),int(min(5,max(0,(float(value)+1.5)/.5)))
            with gzip.open(run_dir/"episodes.csv.gz","rt",newline="") as log:
                for r in csv.DictReader(log):
                    k=classify(r["vx_cmd"])
                    steps=int(float(r["episode_steps"]))
                    fall=int(float(r["fall"]))
                    assert int(float(r["vx_bin"]))==k[1]
                    d=acc[k]
                    d["assigned"]+=1
                    d["completed"]+=1
                    d["falls"]+=fall
                    d["completed_full"]+=int(steps==1000 and not fall)
                    d["steps"]+=steps
            for r in read(run_dir/"final_active_episodes.csv"):
                k=classify(r["vx_cmd"])
                assert int(r["vx_bin"])==k[1]
                steps=int(r["steps"])
                d=acc[k]
                d["assigned"]+=1
                d["boundary_active"]+=1
                d["boundary_positive_steps"]+=int(steps>0)
                d["steps"]+=steps
            budget=json.loads((run_dir/"receipt.json").read_text())["steps"]
            # Cached Brax reset plus category accounting should cover every simulated step.
            residual=budget-sum(d["steps"] for d in acc.values())
            for d in acc.values():
                assert d["assigned"]==d["completed"]+d["boundary_active"]
            exposure.append(dict(model=key,environment_steps=budget,residual_steps=residual,
                                 strata=[dict(dir=k[0],vx_bin=k[1],**d) for k,d in sorted(acc.items())]))
    development=[dict(update=i,**score(read(source/"results/development"/"F_9001"/f"{i:04d}"/"straight.csv")))
                 for i in (250,500,1000)]
    dump(out,dict(config_sha256=sha(source/"configs/frozen.json"),source_csv=provenance,models=models,
                  groups={f"{a}/{s}":score(r) for (a,s),r in groups.items()},
                  models_no_positive_straight=sum(m["positive_straight"]["passed"]==0 for m in models),
                  dev_straight=development,selection="vx positive/negative, pooled balanced grid cells",
                  train_exposure=exposure))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.source,a.out)

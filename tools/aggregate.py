"""Aggregate full fixed-manifest evaluation without conflating episodes with seeds."""
import argparse
import csv
from collections import defaultdict
import math

import numpy as np
from scipy.stats import t

from go1study.project import ROOT, config, digest, load_json, write_json

METRICS = ("success", "failed", "survival_rmse", "fixed_horizon_rmse", "roll_rms_deg", "pitch_rms_deg",
           "mean_action_delta", "action_delta_sum", "actual_exposed", "failed_before_push", "force_peak_n")


def to_number(value):
    if value in ("True", "False"):
        return float(value == "True")
    return float(value)


def dump(path, rows):
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(sequence):
    ar = np.array(sequence, dtype=float)
    mean = ar.mean()
    sd = ar.std(ddof=1)
    half=t.ppf(.975,len(ar)-1)*sd/math.sqrt(len(ar))
    return {"mean":float(mean),"sd":float(sd),"ci_low":float(mean-half),"ci_high":float(mean+half)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    settings=config()
    if args.smoke:
        assert interval([1.0,2.0,3.0])["mean"]==2
        print("Seed-level interval smoke OK")
        return
    out=ROOT/"results"
    manifest=ROOT/"configs/eval_manifest.json"
    sha=digest(manifest)
    benchmark=load_json(manifest)
    workspace = load_json(ROOT / "configs/runtime_capacity.json")["rough_constraint_rows_per_env"]
    seed_rows,rows,detail=[],[],[]
    measured={}
    for group in settings["groups"]:
        for seed in settings["training"]["seeds"]:
            for scene,part in benchmark["scenes"].items():
                stem=out/"episodes"/f"{group}_{seed}_{scene}"
                runtime=load_json(stem.with_suffix(".json"))
                assert runtime["manifest_sha256"]==sha
                if scene == "S3" and runtime.get("constraint_workspace_rows") != workspace:
                    raise RuntimeError(f"Unverified S3 constraint workspace for {group}/{seed}; preserve and replace this numerical run")
                model=ROOT/"logs/train"/group/str(seed)/"final.pt"
                assert runtime["checkpoint_sha256"]==digest(model)
                with stem.with_suffix(".csv").open() as stream:
                    records=list(csv.DictReader(stream))
                assert len(records)==len(part["items"])==runtime["rows"]
                assert [int(x["episode"]) for x in records]==list(range(len(records)))
                assert [int(x["speed_bin"]) for x in records]==[x["speed_bin"] for x in part["items"]]
                bins=defaultdict(list)
                for item in records:
                    bins[int(item["speed_bin"])].append(item)
                for metric in METRICS:
                    means={b:np.mean([to_number(r[metric]) for r in rs]) for b,rs in bins.items()}
                    value=float(np.mean(list(means.values())))
                    measured[group,scene,seed,metric]=value
                    seed_rows.append({"group":group,"seed":seed,"scene":scene,"metric":metric,
                                      "value":value,"episodes":len(records)})
                    for b,mean in means.items():
                        detail.append({"group":group,"seed":seed,"scene":scene,"speed_bin":b,"metric":metric,
                                       "value":float(mean),"episodes":len(bins[b])})
    for group in settings["groups"]:
        for scene in benchmark["scenes"]:
            for metric in METRICS:
                values=[measured[group,scene,s,metric] for s in settings["training"]["seeds"]]
                rows.append({"group":group,"scene":scene,"metric":metric,"n_seeds":len(values),**interval(values)})
    pair=[]
    for ref in ("B0","B1","B3"):
        for scene,metric in (("S1","fixed_horizon_rmse"),("S2","success"),("S2","failed"),("S3","success"),("S4","success"),("S2","mean_action_delta")):
            changes=[measured["B2",scene,s,metric]-measured[ref,scene,s,metric] for s in settings["training"]["seeds"]]
            pair.append({"method":"B2","reference":ref,"scene":scene,"metric":metric,"seed_differences":changes,**interval(changes)})
    dump(out/"summary.csv",rows)
    dump(out/"per_seed.csv",seed_rows)
    dump(out/"per_speed.csv",detail)
    dump(out/"paired_contrasts.csv",pair)
    md=["| 配置 | 场景 | 指标 | 均值 ± SD | 95% t 区间 |","|---|---|---|---:|---:|"]
    for row in rows:
        md.append(f"| {row['group']} | {row['scene']} | {row['metric']} | {row['mean']:.5f} ± {row['sd']:.5f} | [{row['ci_low']:.5f}, {row['ci_high']:.5f}] |")
    (out/"summary.md").write_text("\n".join(md)+"\n\n阶段先按速度档等权汇总，再对训练种子等权汇总。区间不截断。\n")
    write_json(out/"coverage.json",{"models":len(settings["groups"])*len(settings["training"]["seeds"]),
                                    "scenes":len(benchmark["scenes"]),"rows":sum(len(benchmark["scenes"][s]["items"]) for s in benchmark["scenes"])*12,
                                    "manifest_sha256":sha,"seeds":settings["training"]["seeds"]})


if __name__=="__main__":
    main()


"""Rebuild the root-cause study's evaluation and matched optimizer summary."""
import argparse
from pathlib import Path

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import dump,load_csv
from tools.v3_stats import calculate,evaluate_csv
from tools.v3_eval import SPEC,V2


def compute(results,config_dir,out,v2_eval_dir):
    spec=load_json(config_dir/"v3.json")
    old=config_dir/"eval_manifest_v2.json"
    new=config_dir/"eval_manifest_v3_diagnostic.json"
    old_cases=load_json(old)["flat"]["cases"]
    new_cases=load_json(new)["flat"]["cases"]
    m1=[]
    for seed in spec["retrospective_seeds"]:
        for label in ("BASE","B0","B1","B2","B3"):
            source=results/"m1"/f"BASE_{seed}_flat.csv" if label=="BASE" else v2_eval_dir/f"{label}_{seed}_flat.csv"
            cells=evaluate_csv(source,old_cases,digest(old))
            m1.append({"group":label,"seed":seed,**calculate(cells,spec["motion_gate"])})
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"m1_recomputed.csv",m1)
    controls=[]
    for path in sorted((results/"diagnostic").glob("*/*/*.csv")):
        if not path.stem.isdigit():
            continue
        cells=evaluate_csv(path,new_cases,digest(new))
        controls.append({"group":path.parent.parent.name,"seed":int(path.parent.name),"update":int(path.stem),
                         **calculate(cells,spec["motion_gate"])})
    if controls:
        dump(out/"controls.csv",controls)
    record={"base_evaluation_models":sum(r["group"]=="BASE" for r in m1),"base_evaluation_episodes":1500,
            "m1_rows":len(m1),"control_checkpoint_evaluations":len(controls),
            "control_evaluation_episodes":len(controls)*len(new_cases),
            "m1_manifest_sha256":digest(old),"diagnostic_manifest_sha256":digest(new)}
    write_json(out/"recompute_receipt.json",record)
    print(record,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--configs",type=Path,default=ROOT/"configs")
    p.add_argument("--out",type=Path,default=ROOT/"results/summaries")
    p.add_argument("--v2-eval-dir",type=Path,default=V2/"results/push")
    a=p.parse_args()
    compute(a.results,a.configs,a.out,a.v2_eval_dir)


if __name__=="__main__":
    main()

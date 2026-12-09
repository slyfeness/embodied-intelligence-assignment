"""Promote the common development protocol, retaining observed baseline receipts."""
import csv
import json
from pathlib import Path
from statistics import mean

from eval.cases import cases
from train.run import dump, sha


def main():
    source=Path("configs/development.json")
    config=json.loads(source.read_text())
    dev=config["development_seed"]
    original=Path("logs/development")/f"F_{dev}"
    receipt=json.loads((original/"receipt.json").read_text())
    assert receipt["updates"]==config["training"]["updates"]
    summaries=[]
    for update in (250,500,1000):
        folder=Path("results/development")/f"F_{dev}"/f"{update:04d}"
        for scenario in ("main","straight"):
            file=folder/f"{scenario}.csv"
            proof=json.loads((folder/f"{scenario}.json").read_text())
            assert sha(file)==proof["csv_sha256"] and proof["checkpoint_sha256"]==receipt["checkpoint_sha256"][str(update)]
            with file.open(newline="") as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==proof["episodes"] and len(rows)
            summaries.append(dict(update=update,scenario=scenario,episodes=len(rows),
                joint_success=mean(r["success"]=="True" for r in rows),falls=sum(r["stop"]=="FALL" for r in rows),
                numerical=proof["numerical"],velocity_rmse=mean(float(r["rmse_v"]) for r in rows),
                yaw_rmse=mean(float(r["rmse_yaw"]) for r in rows),source_csv_sha256=sha(file)))
    config["frozen"]=True
    config["evaluation"]["seed"]=571539
    config["development_receipt"]={"config_sha256":sha(source),"policy_receipt_sha256":sha(original/"receipt.json"),
         "elapsed_seconds":receipt["seconds"],"full_steps":receipt["steps"],"observations":summaries,
         "decision":"保留预设指令范围和1000更新。仅独立固定课程基线提供难度与运行核验，正式各组未参与定标。"}
    target=Path("configs/frozen.json")
    if target.exists():
        assert json.loads(target.read_text())==config
    else:
        dump(target,config)
        dump("configs/frozen_cases.json",cases(config))
    print(json.dumps(summaries,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()


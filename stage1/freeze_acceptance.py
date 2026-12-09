"""Seal actual evaluation cases and the motor-control thresholds before acceptance training."""
import csv
import json
from pathlib import Path

from train.run import dump, sha

BASE=Path("stage1")


def main():
    protocol=BASE/"configs/protocol.json"
    resolved=BASE/"configs/native_runtime.json"
    source=BASE/"data/native/dev/9001"
    baseline=json.loads(protocol.read_text())
    actual=json.loads(resolved.read_text())
    train=json.loads((source/"receipt.json").read_text())
    assert train["seed"]==baseline["official_baseline"]["development_seed"]
    assert train["impl"]==actual["impl"] and train["updates"]==1000
    checks=[]
    for n in baseline["official_baseline"]["checkpoints"]:
        folder=BASE/"data/native_eval/dev"/f"{train['seed']}_{n}"
        proof=json.loads((folder/"receipt.json").read_text())
        path=folder/"episodes.csv"
        assert proof["controller_backend"]==actual["impl"]
        assert sha(path)==proof["episodes_sha256"]
        assert proof["checkpoint_sha256"]==train["snapshots"][str(n)]
        with path.open(newline="") as f:
            rows=list(csv.DictReader(f))
        checks.append(dict(update=n,episodes=len(rows),cases_passed=sum(r["success"]=="True" for r in rows),
                      falls=sum(r["stop"]=="FALL" for r in rows),numeric=sum(r["stop"]=="NUMERICAL" for r in rows),
                      episodes_sha256=sha(path)))
    e=baseline["evaluation"]
    cases=[dict(vx=v,vy=0.,yaw=w,cell=None,seed=s) for v,w in e["fixed_cases_vx_yaw"]
            for s in range(e["formal_eval_seed_first"],e["formal_eval_seed_first"]+e["formal_eval_seeds"])]
    exact={"protocol_sha256":sha(protocol),"native_runtime_sha256":sha(resolved),"dev_receipt_sha256":sha(source/"receipt.json"),
           "training_seeds":baseline["official_baseline"]["acceptance_seeds"],
           "gate":baseline["formal_gate"],"development":checks,"cases":cases}
    manifest=BASE/"configs/formal_plan.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())==exact
    else:
        dump(manifest,exact)
    print("Frozen formal acceptance:",manifest,sha(manifest),flush=True)
    print(json.dumps(checks),flush=True)


if __name__=="__main__":
    main()

"""Retrospectively evaluate predetermined training-budget checkpoints."""
from statistics import mean

from go1study.project import ROOT,digest,load_json
from tools.v2_grid import run_grid
from tools.v2_stats import dump,load_csv


def main():
    frozen=load_json(ROOT/"configs/v2_training_frozen.json")
    spec=load_json(ROOT/"configs/v2.json")
    schedules=(250,500,750)
    groups=("B0","B1","B2","B3")
    matched=load_json(ROOT/"logs/queues/M4-stage2-eval/receipt.json")
    expected={f"{g}-{s}" for g in groups for s in spec["formal_seeds"]}
    assert not matched["failures"] and {item["task"] for item in matched["done"]}==expected
    tasks=[]
    for update in schedules:
        for seed in spec["formal_seeds"]:
            for group in groups:
                args=["--phase","push","--group",group,"--seed",str(seed),"--progress-update",str(update)]
                tasks.append((f"{group}-{seed}-{update}","eval.evaluate",args))
    run_grid("M4-efficiency",tasks)
    results=[]
    capacity=frozen["budget"]["environments"]*frozen["budget"]["steps_per_update"]
    for group in groups:
        for seed in spec["formal_seeds"]:
            for update in schedules+(frozen["budget"]["updates"]-1,):
                final=update==frozen["budget"]["updates"]-1
                cp=ROOT/"logs/push"/group/str(seed)/("final.pt" if final else f"model_{update}.pt")
                data=ROOT/"results"/("push" if final else "efficiency")
                stem=f"{group}_{seed}_flat" if final else f"{group}_{seed}_{update}_flat"
                assert load_json(data/(stem+".json"))["checkpoint_sha256"]==digest(cp)
                rows=[r for r in load_csv(data/(stem+".csv")) if float(r["push_amplitude_a"])==1.5]
                assert len(rows)==60
                results.append({"group":group,"seed":seed,"completed_updates":update+1,
                                "stage2_environment_steps":(update+1)*capacity,
                                "recovery":mean(r["recovered"]=="True" for r in rows),
                                "recovery_and_survival":mean(r["recovered_and_survived"]=="True" for r in rows),
                                "tracking":mean(float(r["tracking_reward_full_horizon"]) for r in rows)})
    dump(ROOT/"results/efficiency/learning_curve.csv",results)


if __name__=="__main__":
    main()

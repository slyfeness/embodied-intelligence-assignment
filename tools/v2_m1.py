"""Evaluate the exact V1 checkpoint population with the V2 outcome contract."""
from eval.evaluate import freeze_manifests
from go1study.project import ROOT, config, load_json
from tools.v2_grid import run_grid


def main():
    freeze_manifests(config(),load_json(ROOT/"configs/v2.json"))
    queue=[]
    for seed in (101,202,303):
        for group in ("B0","B1","B2","B3"):
            args=["--phase","v1","--group",group,"--seed",str(seed)]
            queue.append((f"{group}-{seed}","eval.evaluate",args))
    run_grid("M1-smoke",[("B0-101","eval.evaluate",queue[0][2]+["--smoke"])],slots=1)
    run_grid("M1-v1-paired",queue)


if __name__=="__main__":
    main()

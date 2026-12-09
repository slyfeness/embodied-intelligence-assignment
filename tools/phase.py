"""Run one subprocess per card; all GPU phases use the resident Slurm lock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

from train.run import dump, sha


def execute(mod,*args,env=None,log=None):
    cmd=[sys.executable,"-m",mod,*map(str,args)]
    if log is None:
        subprocess.run(cmd,check=True,env=env)
    else:
        with log.open("a") as stream:
            subprocess.run(cmd,check=True,env=env,stdout=stream,stderr=subprocess.STDOUT)


def dispatch(label,jobs):
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices)==4
    output=Path("logs/dispatch")/label
    output.mkdir(exist_ok=True,parents=True)
    meters=output/"gpu.csv"
    smi=subprocess.Popen(["nvidia-smi","--id="+",".join(devices),
        "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits","-l","5"],
        stdout=meters.open("w"),stderr=subprocess.STDOUT)
    lock=threading.Lock()
    results=[]
    order=[]
    for i,job in enumerate(jobs):
        order.append((devices[i%4],job))
    def device_loop(device):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,WARP_CACHE_PATH=str(Path("cache/warp")/f"gpu-{device}"))
        Path(env["WARP_CACHE_PATH"]).mkdir(exist_ok=True,parents=True)
        for card,(name,worker,args) in order:
            if card!=device:
                continue
            start=time.perf_counter()
            print(label,"starting",name,"on GPU",device,flush=True)
            error=None
            try:
                execute(worker,*args,env=env,log=output/f"{name}.log")
            except subprocess.CalledProcessError as e:
                error=e.returncode
            row=dict(name=name,device=device,seconds=time.perf_counter()-start,exit_code=error or 0)
            with lock:
                results.append(row)
                dump(output/"receipt.json",results)
            print(label,row,flush=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(device_loop,devices))
    finally:
        smi.terminate()
        smi.wait()
    assert len(results)==len(jobs) and all(x["exit_code"]==0 for x in results)


def train_job(arm,seed,scope,smoke=False):
    config=Path("configs")/("frozen.json" if scope=="formal" else "development.json")
    key=f"{arm}_{seed}"
    output=Path("logs")/("smoke" if smoke else scope)/key
    return (key,"train.run",["--config",config,"--arm",arm,"--seed",seed,"--kind",scope,"--output",output,
                           *(["--smoke"] if smoke else [])])


def eval_job(arm,seed,n,scope,scenes,trace=False,smoke=False):
    settings="frozen" if scope=="formal" else "development"
    source="smoke" if smoke else scope
    key=f"{arm}_{seed}"
    output=Path("results")/("smoke" if smoke else scope)/key/f"{n:04d}"
    return (key+f"-{n:04d}","eval.run",["--config",f"configs/{settings}.json","--cases",f"configs/{settings}_cases.json",
        "--checkpoint",f"logs/{source}/{key}/update_{n:04d}.pt","--out",output,"--scenes",*scenes,
        *(["--trace"] if trace else []),*(["--smoke"] if smoke else [])])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("smoke","smoke-eval","development","development-eval","formal","formal-eval","verify"))
    a=p.parse_args()
    plan=json.loads(Path("configs/development.json").read_text())
    seed=plan["development_seed"]
    arms=("F","B","G","G-R")
    if a.phase=="smoke":
        dispatch(a.phase,[train_job(arm,seed,"development",smoke=True) for arm in arms])
    elif a.phase=="smoke-eval":
        dispatch(a.phase,[eval_job("F",seed,3,"development",["straight","slope"],trace=True,smoke=True)])
    elif a.phase=="development":
        dispatch(a.phase,[train_job("F",seed,"development")])
    elif a.phase=="development-eval":
        dispatch(a.phase,[eval_job("F",seed,n,"development",["main","straight"]) for n in (250,500,1000)])
    elif a.phase=="formal":
        frozen=json.loads(Path("configs/frozen.json").read_text())
        schedule=[]
        generator=random.Random(338001)
        for seed in frozen["formal_seeds"]:
            batch=list(arms)
            generator.shuffle(batch)
            schedule.extend([(arm,seed) for arm in batch])
        dump("results/formal_schedule.json",schedule)
        dispatch(a.phase,[train_job(arm,seed,"formal") for arm,seed in schedule])
    elif a.phase=="verify":
        frozen=json.loads(Path("configs/frozen.json").read_text())
        updates=frozen["training"]["updates"]
        rows=list(csv.DictReader((Path("results/formal/G_101")/f"{updates:04d}"/"straight.csv").open()))
        ranked=sorted(rows,key=lambda row:(row["success"]!="True",row["stop"]!="HORIZON",
                                            float(row["rmse_v"]),int(row["episode"])))
        case=ranked[0]["episode"]
        dispatch(a.phase,[("G_101","eval.verify_minimal",
            [f"logs/formal/G_101/update_{updates:04d}.pt","--case",case,"--out","results/replay_g101"])])
        row=list(csv.DictReader(Path("results/replay_g101/straight.csv").open()))[0]
        assert row["seed"]==ranked[0]["seed"],case
        dump("results/replay_g101/check.json",dict(case=int(case),original=ranked[0],replay=row))
    else:
        frozen=json.loads(Path("configs/frozen.json").read_text())
        updates=frozen["training"]["updates"]
        jobs=[]
        for seed in frozen["formal_seeds"]:
            for arm in arms:
                for n in (0,round(updates*.25),round(updates*.5),round(updates*.75),updates):
                    scenes=["main"] if n!=updates else ["main","straight","slope","push","noise0","noise1","noise2"]
                    jobs.append(eval_job(arm,seed,n,"formal",scenes,trace=n==updates and arm=="G" and seed==frozen["formal_seeds"][0]))
        dispatch(a.phase,jobs)


if __name__=="__main__":
    main()

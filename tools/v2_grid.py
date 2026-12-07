"""Run independent one-device processes and retain exact runtime receipts."""
from collections import Counter
import json
import os
import subprocess
import sys
import time

from go1study.project import ROOT, write_json


def run_grid(label, tasks, slots=2):
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices)!=4:
        raise RuntimeError("V2 requires the existing four-device allocation")
    work=ROOT/"logs"/"queues"/label
    work.mkdir(parents=True,exist_ok=True)
    entries=[(gpu,worker) for worker in range(slots) for gpu in devices]
    pending=list(tasks)
    active={}
    done=[]
    attempt=Counter()
    failure=[]
    started=time.monotonic()
    with (work/"gpu.csv").open("a") as rows, (work/"events.jsonl").open("a",buffering=1) as events:
        sampler=subprocess.Popen(
            ["nvidia-smi","--id="+",".join(devices),"--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits","-l","5"], stdout=rows,stderr=subprocess.STDOUT)
        try:
            while pending or active:
                for entry in entries:
                    if not pending or entry in active:
                        continue
                    name,module,args=pending.pop(0)
                    attempt[name]+=1
                    gpu,worker=entry
                    cache=ROOT/"cache"/"warp"/f"gpu{gpu}-worker{worker}"
                    cache.mkdir(parents=True,exist_ok=True)
                    logfile=work/f"{name}.{attempt[name]}.{time.time_ns()}.log"
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,WARP_CACHE_PATH=str(cache))
                    with logfile.open("w") as output:
                        proc=subprocess.Popen([sys.executable,"-m",module,*args],
                                              cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
                    active[entry]=(proc,name,module,args,time.monotonic(),logfile)
                    print(json.dumps({"event":"start","task":name,"device":gpu,"log":str(logfile.relative_to(ROOT))}),file=events)
                time.sleep(2)
                for entry,(proc,name,module,args,begin,logfile) in list(active.items()):
                    code=proc.poll()
                    if code is None:
                        continue
                    del active[entry]
                    result={"event":"completed" if code==0 else "failed","task":name,"returncode":code,
                            "elapsed_seconds":time.monotonic()-begin,"log":str(logfile.relative_to(ROOT))}
                    print(json.dumps(result),file=events)
                    print(json.dumps(result),flush=True)
                    if code==0:
                        done.append(result)
                    else:
                        failure.append(result)
        finally:
            sampler.terminate()
            sampler.wait()
            for proc,*_ in active.values():
                proc.terminate()
    write_json(work/"receipt.json",{"done":done,"failures":failure,"wall_seconds":time.monotonic()-started})
    if failure:
        raise RuntimeError(f"{len(failure)} tasks failed in {label}")

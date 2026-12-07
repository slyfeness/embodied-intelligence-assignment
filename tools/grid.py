"""Independent Go1 processes, one explicitly masked CUDA device each."""
import argparse
from collections import Counter
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time

from go1study.project import ROOT, config, digest, load_json, write_json


def run_cli(module, args, gpu, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    environ = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    with log.open("w") as output:
        return subprocess.Popen([sys.executable, "-m", module, *args], cwd=ROOT, env=environ,
                                stdout=output, stderr=subprocess.STDOUT)


def gpu_monitor(path, gpu):
    with path.open("w") as output:
        return subprocess.Popen(["nvidia-smi", "--id="+gpu, "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits", "-l", "1"], stdout=output, stderr=subprocess.STDOUT)


def probe(gpus, options):
    out = ROOT / "logs/probe"
    out.mkdir(exist_ok=True)
    seed = str(options["development_seed"])
    probe_receipt = ROOT / "results/probe_receipt.json"
    if probe_receipt.exists():
        return
    def wave(count):
        anchor = gpus[0]
        monitor_path = out / f"gpu-{count}.csv"
        monitor = gpu_monitor(monitor_path, anchor)
        prefix = f"parallel{count}"
        deadline = time.monotonic()
        try:
            jobs = []
            for i in range(count):
                name = f"{prefix}-{i}"
                process = run_cli("go1study.training", ["--group","B0","--seed",seed,"--probe","--probe-name",name],
                                  anchor, out / f"{name}.log")
                jobs.append((name, process))
            reports = []
            for name, process in jobs:
                if process.wait() != 0:
                    raise RuntimeError(f"Probe failed. See logs/probe/{name}.log")
                reports.append(load_json(out / name / seed / "receipt.json"))
        finally:
            monitor.terminate()
            monitor.wait(timeout=15)
        samples = []
        with monitor_path.open() as stream:
            for row in csv.reader(stream):
                try:
                    samples.append(tuple(int(x) for x in row[1:4]))
                except ValueError:
                    continue
        active = [row for row in samples if row[0] > 10]
        group_steady = sum(row["environment_steps"] for row in reports) / (time.monotonic() - deadline)
        result = {"processes": count, "elapsed_seconds": time.monotonic() - deadline,
                  "end_to_end_steps_per_second":group_steady,
                  "median_nonidle_gpu_utilization": statistics.median(x[0] for x in active) if active else None,
                  "peak_gpu_mib":max((x[1] for x in samples), default=0),
                  "memory_total_mib":max((x[2] for x in samples), default=0),
                  "combined_steady_steps_per_second": sum(r["steady_steps_per_second"] for r in reports),
                  "runs": reports, "sample_count": len(samples)}
        write_json(out / f"wave_{count}.json", result)
        return result
    single = wave(1)
    readings = [single]
    util, memory = single["median_nonidle_gpu_utilization"], single["peak_gpu_mib"]
    if util is not None and util < 92 and memory and memory * 2.2 < single["memory_total_mib"]:
        try:
            readings.append(wave(2))
        except RuntimeError as exc:
            (out / "parallel_probe_failure.txt").write_text(str(exc)+"\n")
    pick = single
    if len(readings)>1 and readings[1]["combined_steady_steps_per_second"] >= 1.10*single["combined_steady_steps_per_second"]:
        pick = readings[1]
    # Keep the declared candidate unless real steady throughput makes the current allocation insufficient.
    steps = options["envs"] * options["steps"]
    job = os.environ["SLURM_JOB_ID"]
    slurm = subprocess.run(["scontrol","show","job","-o",job], check=True, capture_output=True, text=True).stdout
    fields = dict(item.split("=",1) for item in slurm.split() if "=" in item)
    expiry = time.mktime(time.strptime(fields["EndTime"], "%Y-%m-%dT%H:%M:%S"))
    original_submit = load_json(ROOT / "results/timing_start.json")["unix"]
    time_left = min(expiry, original_submit + 48*3600) - time.time()
    reserved = 5 * 3600
    options_updates = int(options["updates"])
    waves = math.ceil(13/(4*pick["processes"]))
    slowest = min(run["steady_steps_per_second"] for run in pick["runs"])
    max_updates = max(0, int((time_left-reserved)*0.75*slowest/(steps*waves)))
    if options_updates > max_updates:
        options_updates = (max_updates // 25)*25
    if options_updates < 25:
        raise RuntimeError("The proven allocation cannot fit the smallest common train budget")
    budget = {"environments":options["envs"],"updates":options_updates,"steps_per_update":options["steps"],
              "environment_steps":steps*options_updates,"processes_per_gpu":pick["processes"],
              "source":"observed production-size probe; identical budgets for B0–B3 and B0/9001",
              "probe_config_sha256":digest(ROOT/"configs/study.json")}
    write_json(ROOT / "configs/training_budget.json", budget)
    write_json(probe_receipt, {"measurements":readings,"chosen_parallel":pick["processes"],"budget":budget})
    print(json.dumps(budget),flush=True)


def run_queue(gpus, tasks, slots, phase):
    root = ROOT / "logs" / ("grid_" + phase)
    root.mkdir(exist_ok=True)
    def is_done(spec):
        group, seed = spec
        if phase == "train":
            return (ROOT / "logs/train" / group / str(seed) / "receipt.json").exists()
        return all((ROOT / "results/episodes" / f"{group}_{seed}_{scene}.json").exists() for scene in ("S1","S2","S3","S4"))
    pending = [t for t in tasks if not is_done(t)]
    if not pending and (root / "receipt.json").exists():
        previous = load_json(root / "receipt.json")
        if previous["done"] == len(tasks) and not previous["fails"]:
            return
    active, failures = {}, []
    attempts = Counter()
    start = time.monotonic()
    with (root / "events.jsonl").open("a", buffering=1) as journal:
        def emit(**payload):
            row = {"unix":time.time(),"phase":phase,**payload}
            print(json.dumps(row),file=journal)
            print(json.dumps(row),flush=True)
        try:
            while pending or active:
                count = Counter(g for _,g,_ in active.values())
                for task in pending.copy():
                    choices = sorted(gpus,key=lambda g:(count[g],g))
                    desired = next((g for g in choices if count[g]<slots),None)
                    if desired is None:
                        break
                    group, seed = task
                    attempts[task] += 1
                    run = ROOT / "logs/train" / group / str(seed)
                    if phase == "train" and (run / "configuration.json").exists() and not is_done(task):
                        run.rename(run.with_name(f"{seed}.unfinished-{int(time.time())}"))
                    args = ["--group",group,"--seed",str(seed)]
                    module = "go1study.training" if phase == "train" else "eval.evaluate"
                    if phase == "train" and seed == 9001:
                        args.extend(["--phase","development"])
                    out = root / f"{group}-{seed}-{attempts[task]}-{time.time_ns()}.log"
                    process = run_cli(module,args,desired,out)
                    emit(event="start",group=group,seed=seed,gpu=desired,pid=process.pid,log=str(out))
                    active[task]=(process,desired,time.monotonic())
                    count[desired]+=1
                    pending.remove(task)
                time.sleep(3)
                for t, (process,gpu,begin) in list(active.items()):
                    rc=process.poll()
                    if rc is None:
                        continue
                    del active[t]
                    done=rc==0 and is_done(t)
                    emit(event="complete" if done else "failure",group=t[0],seed=t[1],gpu=gpu,
                         code=rc,seconds=time.monotonic()-begin)
                    if not done:
                        if attempts[t]<2:
                            pending.append(t)
                        else:
                            failures.append(t)
        finally:
            for process,_,_ in active.values():
                if process.poll() is None:
                    process.terminate()
    write_json(root / "receipt.json",{"planned":len(tasks),"done":sum(is_done(t) for t in tasks),
                                     "fails":failures,"elapsed_seconds":time.monotonic()-start})
    if failures:
        raise RuntimeError(f"Failures recorded in {root}: {failures}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["probe","train","eval"],required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    gpus=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(gpus)!=4:
        raise RuntimeError("Required four allocated CUDA devices")
    settings=config()
    opts=settings["training"]
    if args.smoke:
        print({"devices":gpus,"groups":list(settings["groups"]),"seeds":opts["seeds"]})
        return
    if args.phase=="probe":
        probe(gpus,opts)
        return
    budget=load_json(ROOT/"configs/training_budget.json")
    tasks=[(g,s) for s in opts["seeds"] for g in settings["groups"]]
    if args.phase=="train":
        if not (ROOT / "results/EXTRA_SCENARIOS_SMOKE_OK").exists():
            smoke=[]
            for idx,scene in enumerate(("S3","S4")):
                argv=["--group","B0","--seed",str(opts["development_seed"]),"--scene",scene,
                      "--smoke","--horizon","20"]
                proc=run_cli("eval.evaluate",argv,gpus[idx],ROOT/"logs"/f"smoke_{scene}.log")
                smoke.append((scene,proc))
            for scene,proc in smoke:
                if proc.wait()!=0:
                    raise RuntimeError(f"Smoke scenario {scene} failed; see logs/smoke_{scene}.log")
            (ROOT / "results/EXTRA_SCENARIOS_SMOKE_OK").touch()
        tasks.insert(4,("B0",opts["development_seed"]))
    run_queue(gpus,tasks,budget["processes_per_gpu"],args.phase)


if __name__=="__main__":
    main()


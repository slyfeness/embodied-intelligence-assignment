"""Compute GPU-slot time, observed utilization and throughput from Slurm worker receipts."""
import csv
from statistics import mean,median

from go1study.project import ROOT,load_json,write_json


def main():
    phases=[]
    for path in sorted((ROOT/"logs/queues").glob("V4-*/receipt.json")):
        r=load_json(path)
        with (path.parent/"gpu.csv").open() as f:
            raw=list(csv.reader(f))
        by={}
        for row in raw:
            if len(row)!=6 or not all(row[k].strip().isdigit() for k in (1,3,4)):
                continue
            by.setdefault(int(row[1]),[]).append((int(row[3]),int(row[4])))
        assert set(by) and all(v for v in by.values())
        cap=len(by)*r["wall_seconds"]/3600
        phases.append({"queue":path.parent.name,"allocated_devices":len(by),"wall_seconds":r["wall_seconds"],
                       "allocated_gpu_hours":cap,"completed_tasks":len(r["done"]),"failed_tasks":len(r["failures"]),
                       "process_hours":sum(x["elapsed_seconds"] for x in r["done"]+r["failures"])/3600,
                       "median_process_wall_seconds":median(x["elapsed_seconds"] for x in r["done"]+r["failures"]),
                       "measurements_by_card":{card:{"samples":len(v),"mean_utilization_pct":mean(i for i,_ in v),
                          "peak_memory_MiB":max(m for _,m in v)} for card,v in by.items()}})
    write_json(ROOT/"results/v4_cost_receipt.json",{"evaluation_note":"GPU observations include compile, utilization sampling and worker-tail idle. CPU evaluation job time is recorded separately.",
                 "gpu_phases":phases,"total_allocated_gpu_hours":sum(x["allocated_gpu_hours"] for x in phases)})
    print("Measured GPU phases",len(phases),flush=True)


if __name__=="__main__":
    main()

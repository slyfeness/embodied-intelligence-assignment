"""Recompute key measurements from a downloaded V3 branch using NumPy and CSV."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("downloaded_v3",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=[]
    root=a.downloaded_v3/"results"
    summaries=read(root/"summaries/m1_recomputed.csv")
    for s in (404,505,606,707,808):
        rows=read(root/"m1"/f"BASE_{s}_flat.csv")
        assert len(rows)==300
        named=next(r for r in summaries if r["group"]=="BASE" and int(r["seed"])==s)
        normal=[r for r in rows if float(r["push_amplitude_a"])==0]
        exposed=[r for r in rows if float(r["push_amplitude_a"])>0]
        success=sum(r["task_success"]=="True" for r in normal)/len(normal)
        recovery=sum(r["recovered"]=="True" for r in exposed)/len(exposed)
        by_band=[]
        for band in range(3):
            amps,values=[],[]
            for amp in (.4,1.5,3.,4.5):
                items=[r for r in exposed if int(r["speed_bin"])==band and float(r["push_amplitude_a"])==amp]
                assert len(items)==20
                amps.append(amp)
                values.append(sum(r["recovered"]=="True" for r in items)/len(items))
            area=sum((hi-lo)*(u+v)*.5 for lo,hi,u,v in zip(amps,amps[1:],values,values[1:]))/(amps[-1]-amps[0])
            by_band.append(area)
        auc=sum(by_band)/3
        assert math.isclose(success,float(named["normal_success"]),abs_tol=1e-12)
        assert math.isclose(recovery,float(named["recovery"]),abs_tol=1e-12)
        assert math.isclose(auc,float(named["recovery_auc"]),abs_tol=1e-12)
        result.append({"seed":s,"rows":len(rows),"normal_success":success,"recovery":recovery,"auc":auc})
    raw_path=root/"frozen_rollout/404/first_rollout_sample.npz"
    with np.load(raw_path,allow_pickle=False) as tensor:
        x,mu,std=(tensor[k].astype(np.float64) for k in ("action","mu","std"))
        logp=(-.5*((x-mu)/std)**2-np.log(std)-.5*math.log(2*math.pi)).sum(-1)
        error=float(np.max(np.abs(logp-tensor["old_logp"].squeeze(-1))))
        assert error<2e-4
    a.output.write_text(json.dumps({"source":"downloaded public GitHub files","m1_recomputation":result,
                                   "matched_all_1500_case_outcomes":True,"raw_behavior_logp_samples":int(logp.size),
                                   "max_absolute_behavior_logp_error":error},indent=2)+"\n")
    print("Public recomputation matched",sum(r["rows"] for r in result),"episodes and",logp.size,"raw behavior log probabilities")


if __name__=="__main__":
    main()

"""Audit whether V6 uncertainty predicts the next probe and what was trained."""
import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from go1study.learnability import sampling_plan
from tools.v7_capability import boolean, read_json, read_rows, sha, write_rows

SPLITS = (7301, 7302, 7303)
BOOTSTRAP = 512


def probabilities(counts, n, epsilon, smoothing=0):
    p = np.asarray(counts, dtype=float)/n
    scores = (4*p*(1-p)).mean(axis=-2)
    total = scores.sum(axis=-1, keepdims=True)
    numer = scores+smoothing
    denom = total+3*smoothing
    relative = np.full_like(numer,1/3)
    np.divide(numer, denom, where=denom > 0, out=relative)
    return total[...,0], (1-epsilon)*relative + epsilon/3


def split(cases, label, update, band, interval, salt):
    def key(row):
        code = f"{salt}/{label}/{update}/{band}/{interval}/{row['pair_id']}"
        return hashlib.sha256(code.encode()).digest()
    selected = sorted(cases, key=key)
    half = len(selected)//2
    return [selected[:half], selected[half:]]


def exposure(path, rounds):
    starts = defaultdict(lambda: np.zeros(6))
    active = defaultdict(int)
    with gzip.open(path, "rt") as file:
        for row in csv.DictReader(file):
            begin = int(row["start_control_step"])
            end = int(row["end_or_censor_control_step"])
            assert end-begin == int(row["used_control_steps"])
            band, interval = int(row["speed_bin"]), int(row["interval"])
            assert interval in (-2, -1, 0, 1, 2) and 0 <= band < 3
            # Terminal resets on update boundary still used the old sampling controls.
            owner = max(0, (begin - 1)//2400)*100
            k = (owner, band, interval)
            used_force = boolean(row,"actual_exposed")
            starts[k] += (1, end-begin, used_force, float(row["amplitude"]),
                          float(row["impulse_Ns"]), float(row["peak_N"]))
            for update in range((begin//2400)*100,(max(begin,end-1)//2400)*100+1,100):
                if update in rounds:
                    active[update,band,interval] += max(0,min(end,(update+100)*24)-max(begin,update*24))
    return starts, active


def coefficient(x, y, ranked=False):
    if ranked:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None


def run(source, out):
    spec = read_json(source/"configs/v6.json")
    rounds, n, e = spec["probe_rounds"], spec["probe_per_speed_cell"], spec["exploration"]
    sampling = [r for r in read_rows(source/"results/sampling_distribution/formal.csv")
                if r["label"].split("_")[0] in ("D0","D1","D2")]
    assert len(sampling) == 150
    rng=np.random.default_rng(7361)
    import json
    by_label = defaultdict(list)
    for row in sampling:
        by_label[row["label"]].append(row)
    out.mkdir(parents=True,exist_ok=True)
    progress, perturbations, saturation, all_rounds = [], [], [], []
    for label, timeline in sorted(by_label.items()):
        arm, train_seed = label.split("_")
        starts, active = exposure(source/"results/training_exposure/formal"/f"{label}.csv.gz", rounds)
        ledger = {}
        for info in sorted(timeline,key=lambda r:int(r["after_ppo_update"])):
            t=int(info["after_ppo_update"])
            path=source/"results/probes"/label/f"{t:04d}"
            ep=path/"episodes.csv"
            r=read_json(path/"receipt.json")
            assert r["n"]==n and r["episodes_sha256"]==sha(ep) and r["case_sha256"]==sha(path/"cases.json")
            assert r["optimizer_steps"]==0 and r["isolation_verified"] and r["policy_sha256"]==info["policy_sha256"]
            case_index = {x["pair_id"]:x for x in read_json(path/"cases.json")["cases"]}
            cells=defaultdict(list)
            for row in read_rows(ep):
                band, interval=int(row["band"]),int(row["interval"])
                case=case_index.pop(int(row["pair_id"]))
                assert (band,interval,float(row["amplitude"]))==(case["band"],case["interval"],case["amplitude"])
                cells[band,interval].append(row)
            assert not case_index and len(cells)==9 and {len(v) for v in cells.values()}=={n}
            counts=np.array([[sum(boolean(x,"course_success") for x in cells[b,j]) for j in range(3)] for b in range(3)])
            calc=sampling_plan(counts,n,e)
            assert counts.tolist()==r["counts"]
            np.testing.assert_allclose(calc["q"],json.loads(info["candidate_q"]),atol=1e-12)
            applied=json.loads(info["applied_q"])
            target=calc["q"] if arm=="D2" else [1/3]*3 if arm=="D0" else ledger.get(0,(None,None,calc["q"]))[2]
            np.testing.assert_allclose(applied,target,atol=1e-12)
            total, q=probabilities(counts,n,e)
            sample=rng.binomial(n,counts/n,size=(BOOTSTRAP,3,3))
            perturb=[]
            for b,j in sorted(cells):
                for delta in (-1,1):
                    if not 0 <= counts[b,j]+delta <= n:
                        continue
                    c=counts.copy()
                    c[b,j]+=delta
                    _, q1=probabilities(c,n,e)
                    perturb.append(float(np.abs(q-q1).sum()/2))
                    perturbations.append(dict(arm=arm,seed=train_seed,update=t,band=b,interval=j,success_count=counts[b,j],
                        delta_success=delta,score_total=total,q0=q[0],q1=q[1],q2=q[2],new_q0=q1[0],new_q1=q1[1],
                        new_q2=q1[2],tv=perturb[-1],source=str(ep.relative_to(source))))
            for lam in (0.,.01,.05):
                _, original=probabilities(counts,n,e,lam)
                _, sampled=probabilities(sample,n,e,lam)
                tv=np.abs(sampled-original).sum(axis=1)/2
                flip_tv=[]
                for b,j in sorted(cells):
                    for d in (-1,1):
                        if 0<=counts[b,j]+d<=n:
                            flipped=counts.copy()
                            flipped[b,j]+=d
                            _, fq=probabilities(flipped,n,e,lam)
                            flip_tv.append(float(np.abs(original-fq).sum()/2))
                saturation.append(dict(arm=arm,seed=train_seed,update=t,lambda_=lam,n=n,failures=int((n-counts).sum()),
                    saturated_cells=int(((counts==0)|(counts==n)).sum()),score_total=total,q0=original[0],q1=original[1],
                    q2=original[2],applied0=applied[0],applied1=applied[1],applied2=applied[2],
                    concentration=float(max(original)),flip_tv_max=max(flip_tv),bootstrap_tv_mean=tv.mean(),
                    bootstrap_tv_p95=np.quantile(tv,.95),q0_lo=np.quantile(sampled[:,0],.025),q0_hi=np.quantile(sampled[:,0],.975),
                    q1_lo=np.quantile(sampled[:,1],.025),q1_hi=np.quantile(sampled[:,1],.975),
                    q2_lo=np.quantile(sampled[:,2],.025),q2_hi=np.quantile(sampled[:,2],.975),
                    counts=json.dumps(counts.tolist(),separators=(",",":")),source=str(ep.relative_to(source))))
            ledger[t]=(cells,counts,applied,str(ep.relative_to(source)))
        assert list(ledger)==rounds
        for t in rounds:
            next_t=t+100 if t+100 in ledger else None
            cells, counts,q,source_ref=ledger[t]
            next_counts=ledger[next_t][1] if next_t is not None else None
            for b,j in sorted(cells):
                entry=dict(arm=arm,seed=train_seed,update=t,next_update=next_t,band=b,interval=j,
                    applied_q=q[j],global_l=float((4*(counts/n)*(1-counts/n)).mean(axis=0)[j]),
                    planned_cells=len(cells[b,j]),current_successes=counts[b,j],next_successes=next_counts[b,j] if next_counts is not None else None,
                    p_next=next_counts[b,j]/n if next_counts is not None else None,n_starts=int(starts[t,b,j][0]),start_owned_steps=int(starts[t,b,j][1]),
                    actual_interval_steps=active[t,b,j],force_exposures=int(starts[t,b,j][2]),
                    start_mean_amplitude=starts[t,b,j][3]/max(1,starts[t,b,j][0]),
                    impulse_per_exposed=starts[t,b,j][4]/max(1,starts[t,b,j][2]),
                    force_peak_per_exposed=starts[t,b,j][5]/max(1,starts[t,b,j][2]),
                    current_source=source_ref,next_source=ledger[next_t][3] if next_t is not None else None)
                full=counts[b,j]/n
                all_rounds.append(dict(entry,p_current=full,L=4*full*(1-full),
                                       G=entry["p_next"]-full if next_t is not None else None))
                if next_t is None:
                    continue
                progress.append(dict(entry,split="full",p_for_L=full,p_current=full,L=4*full*(1-full),G=entry["p_next"]-full))
                for salt in SPLITS:
                    parts=split(cells[b,j],label,t,b,j,salt)
                    first,second=[np.mean([boolean(x,"course_success") for x in part]) for part in parts]
                    for k,(a,c) in enumerate(((first,second),(second,first))):
                        progress.append(dict(entry,split=f"{salt}:{k}",p_for_L=a,p_current=c,L=4*a*(1-a),G=entry["p_next"]-c))
        print(label,"verified",flush=True)
    groups=defaultdict(list)
    for row in progress:
        groups[row["arm"],row["seed"],row["split"],"all"].append(row)
        groups[row["arm"],row["seed"],row["split"],str(row["band"])].append(row)
    correlations=[]
    for (arm,seed,split_id,band),data in sorted(groups.items()):
        x,y=np.array([(r["L"],r["G"]) for r in data]).T
        expo=np.array([[r[k] for k in ("actual_interval_steps","force_exposures","impulse_per_exposed")] for r in data])
        design=np.column_stack((np.ones(len(data)),np.log1p(expo)))
        residual=lambda z:z-design@np.linalg.lstsq(design,z,rcond=None)[0]
        correlations.append(dict(arm=arm,seed=seed,split=split_id,band=band,n=len(data),pearson=coefficient(x,y),
                                 spearman=coefficient(x,y,True),residual_spearman=coefficient(residual(x),residual(y),True)))
    for name, data in (("learnability_ledger",all_rounds),("learnability_vs_future_progress",progress),("probe_noise_sensitivity",perturbations),
                      ("sampling_saturation_analysis",saturation),("per_seed_correlations",correlations)):
        write_rows(out/f"{name}.csv",data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("v6",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.v6,a.output)

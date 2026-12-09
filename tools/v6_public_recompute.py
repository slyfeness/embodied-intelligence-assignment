"""Read published raw Go1 V6 evidence and reconstruct its main claims."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,stdev
import tempfile

from tools.v6_feedback_audit import run as audit

T95={1:12.7062047364,2:4.3026527297,3:3.1824463053,4:2.7764451052,5:2.5705818356}
KIND=("strong_recovered_survived_auc","worst_band_strong_recovered_survived_auc")


def load(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def same(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9)


def feedback(root):
    src=root/"results/feedback_audit"
    with tempfile.TemporaryDirectory() as temp:
        scratch=Path(temp)
        (scratch/"sources").symlink_to((src/"sources").resolve(),target_is_directory=True)
        audit(scratch)
        paths=("audit_gate.json","feedback_bias_by_decision.csv","feedback_bias_by_seed.csv","expired_feedback.csv")
        assert all(sha(scratch/f)==sha(src/f) for f in paths)
    return load(src/"audit_gate.json")


def probe(root):
    config=load(root/"configs/v6.json")
    refs={}
    cost={}
    n_rounds=0
    n_episodes=0
    for source in sorted((root/"training/diagnostic").glob("*/*/sampling_decisions.json")):
        label=source.parts[-3]
        if "SMOKE" in label:
            continue
        arm=label.split("_")[0]
        history=load(source)
        ppo=source.with_name("receipt.json")
        if ppo.exists():
            assert [r["update"] for r in history]==config["probe_rounds"]
        count,n_used,n_step=0,0,0
        q=[1/3]*3
        q0=None
        cap=3.
        for point in history:
            update=point["update"]
            receipt=point["probe"]
            folder=root/"results/probes"/label/f"{update:04d}"
            frame=rows(folder/"episodes.csv")
            assert sha(folder/"episodes.csv")==receipt["episodes_sha256"] and sha(folder/"cases.json")==receipt["case_sha256"]
            assert load(folder/"receipt.json")==receipt
            assert len(frame)==576 and len({r["pair_id"] for r in frame})==576
            counts=Counter()
            number=Counter()
            for r in frame:
                b,j=int(r["band"]),int(r["interval"])
                lo,hi=float(r["min"]),float(r["max"])
                expected_range=[.8*cap,cap] if arm=="B1-P" else config["challenge_intervals"][j]
                assert same(lo,expected_range[0]) and same(hi,expected_range[1])
                assert lo-1e-6<=float(r["amplitude"])<=hi
                success=r["actual_exposed"]=="True" and r["recovered"]=="True" and r["survived"]=="True"
                assert success==(r["course_success"]=="True")
                assert not (r["failed_before_push"]=="True" and success)
                number[b,j]+=1
                counts[b,j]+=success
            assert len(number)==9 and set(number.values())=={64}
            if arm=="B1-P":
                p=[sum(counts[b,j] for j in range(3))/192 for b in range(3)]
                assert all(same(a,b) for a,b in zip(p,point["frontier_p"],strict=True))
                if update:
                    cap=min(6,max(.3,cap+(.3 if mean(p)>=.8 else -.3 if mean(p)<.6 else 0)))
                assert same(point["applied_cap"],cap)
            else:
                p=[[counts[b,j]/64 for j in range(3)] for b in range(3)]
                l=[[4*x*(1-x) for x in band] for band in p]
                assert point["p"]==p and point["scores"]==l
                g=[mean(l[b][j] for b in range(3)) for j in range(3)]
                eps=config["exploration"]
                expected=[(1-eps)*x/sum(g)+eps/3 for x in g] if sum(g) else [1/3]*3
                assert all(same(a,b) for a,b in zip(expected,point["q"],strict=True))
                if arm=="D2" or arm=="D1" and update==0:
                    q=expected
                if q0 is None:
                    q0=q
                assert all(same(a,b) for a,b in zip(q,point["applied_q"],strict=True))
                assert same(point["tv_from_zero"],sum(abs(a-b) for a,b in zip(q,q0,strict=True))/2)
            c=receipt["cost"]
            true_used=sum(int(r["steps"]) for r in frame)
            assert true_used==c["used_episode_steps"]
            assert len(frame)*1000==true_used+c["unused_after_episode"]
            assert c["actual_environment_steps"]==len(frame)*1000+c["parallel_padding_steps"]
            count+=len(frame)
            n_used+=true_used
            n_step+=c["actual_environment_steps"]
            n_rounds+=1
        cost[label]={"rounds":len(history),"episodes":count,"used_steps":n_used,"probe_steps":n_step}
        n_episodes+=count
        refs[label]=history
        if ppo.exists():
            r=load(ppo)
            assert r["probe_environment_steps"]==n_step
            assert r["environment_steps"]==r["completed_updates"]*4096*24
    return {"rounds":n_rounds,"episode_rows":n_episodes,"cost":cost}


def training(root):
    result={}
    for source in sorted((root/"results/training_exposure").glob("*/*.csv.gz")):
        label=source.name.removesuffix(".csv.gz")
        matches=list((root/"training/diagnostic"/label).glob("*/sampling_timeline.jsonl"))
        if len(matches)!=1:
            raise ValueError(f"Expected exactly one archived timeline for {label}: {matches}")
        timeline=matches[0]
        initialized=[json.loads(line) for line in timeline.read_text().splitlines()]
        expected=rows(source.with_name(label+"_bins.csv"))
        counts=defaultdict(lambda:dict.fromkeys(("starts","completed","used_control_steps","exposed",
            "early_failures","successes","total_peak_N","total_abs_impulse_Ns","strong_exposed"),0))
        with gzip.open(source,"rt",newline="") as f:
            for r in csv.DictReader(f):
                t=int(r["start_control_step"])
                s=initialized[max(0,(t-1)//24)]
                b,idx=int(r["speed_bin"]),int(r["interval"])
                key=s["update"]//100,b,idx
                assert int(r["sampling_version"])==s["version"] and same(r["cap"],s["caps"][b])
                actual,planned=r["actual_exposed"]=="True",r["planned_push"]=="True"
                a=float(r["amplitude"])
                assert idx==(-2 if not planned else -1 if a<3 else min(int(a)-3,2))
                if idx>=0 and s["rho"] is not None:
                    assert same(r["challenge_q"],s["q"][idx])
                assert not actual or (planned and float(r["peak_N"])>0 and float(r["impulse_Ns"])>0)
                state=counts[key]
                for field,value in (("starts",1),("completed",r["completed"]=="True"),("used_control_steps",int(r["used_control_steps"])),
                                    ("exposed",actual),("early_failures",r["failed_before_push"]=="True"),
                                    ("successes",r["course_success"]=="True"),("total_peak_N",float(r["peak_N"])),
                                    ("total_abs_impulse_Ns",float(r["impulse_Ns"])),("strong_exposed",actual and a>=4.5)):
                    state[field]+=value
        assert len(counts)==len(expected)
        for r in expected:
            c=counts[int(r["block"]),int(r["speed_bin"]),int(r["interval"])]
            assert all(same(value,r[field]) for field,value in c.items())
        total={f:sum(r[f] for r in counts.values()) for f in ("starts","used_control_steps","completed","exposed","strong_exposed")}
        receipt=load(timeline.with_name("receipt.json"))
        assert total["used_control_steps"]==receipt["environment_steps"]
        result[label]=total
    return result


def formal(root):
    data=root/"results/formal"
    if not data.exists():
        return None
    manifest=load(root/"configs/v6_formal_manifest.json")
    terminal=load(root/"results/v6_formal_terminal.json")
    preds={}
    n=0
    for work in sorted(data.glob("*/*")):
        seed=int(work.name)
        arm=work.parent.name.split("_")[0]
        intervals=defaultdict(list)
        for scene,expected in (("flat",360),("rough",20),("ood",60)):
            f,=work.glob(f"*_{scene}.csv")
            records=rows(f)
            assert len(records)==expected
            n+=len(records)
            for r,c in zip(records,manifest[scene]["cases"],strict=True):
                b,a=int(r["speed_bin"]),float(r["push_amplitude_a"])
                assert int(r["episode"])==c["episode"] and (b,a)==(c["speed_bin"],c["a"])
                if scene=="flat" and a in (3,4.5,6):
                    success=r["recovered"]=="True" and r["survived"]=="True"
                    assert success==(r["recovered_and_survived"]=="True")
                    intervals[b,a].append(success)
        assert all(len(x)==20 for x in intervals.values()) and len(intervals)==9
        auc=[(mean(intervals[b,3])+2*mean(intervals[b,4.5])+mean(intervals[b,6]))/4 for b in range(3)]
        preds[arm,seed]={KIND[0]:mean(auc),KIND[1]:min(auc)}
    assert set(preds)=={(r["group"],r["seed"]) for r in terminal["records"] if r["evaluable"]}
    count=0
    for r in rows(root/"results/summary/paired.csv"):
        if r["metric"] not in KIND:
            continue
        a,b=(r["comparison"].rsplit("-",1) if r["comparison"]=="B1-P-B1" else
             ("D2","B1-P") if r["comparison"]=="D2-B1-P" else r["comparison"].split("-"))
        seeds=json.loads(r["seeds"])
        all_seeds=sorted(s for g,s in preds if g==a and (b,s) in preds)
        assert seeds==all_seeds and int(r["n_seeds"])==len(seeds)
        delta=[preds[a,s][r["metric"]]-preds[b,s][r["metric"]] for s in seeds]
        assert all(same(x,y) for x,y in zip(delta,json.loads(r["seed_scores"]),strict=True))
        if delta:
            assert same(mean(delta),r["mean"])
        if len(delta)>1:
            sd=stdev(delta)
            pad=T95[len(delta)-1]*sd/math.sqrt(len(delta))
            assert same(sd,r["sd"]) and same(mean(delta)-pad,r["ci_low"]) and same(mean(delta)+pad,r["ci_high"])
        count+=1
    return {"evaluated_models":len(preds),"episode_rows":n,"core_contrasts":count}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("v6",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    evidence={"feedback":feedback(a.v6),"probes":probe(a.v6),"training":training(a.v6),"formal":formal(a.v6)}
    a.output.write_text(json.dumps(evidence,indent=2)+"\n")

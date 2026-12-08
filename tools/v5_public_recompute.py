"""Recompute V5 public results directly from episode and course observations."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean,stdev


def load(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def near(a,b):
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)


def calibration(root):
    actual={}
    nrows=0
    for path in sorted((root/"results/calibration").glob("*/*/episodes.csv")):
        totals=defaultdict(lambda:[0,0])
        for r in csv_rows(path):
            level=float(r["level"])
            key=(int(r["seed"]),r["policy"],r["mode"],level,int(r["band"]))
            totals[key][0]+=1
            totals[key][1]+=r["course_success" if level else "survived"]=="True"
            nrows+=1
        assert not actual.keys() & totals.keys()
        actual.update(totals)
    expected=csv_rows(root/"results/v5_calibration_cells.csv")
    assert len(expected)==len(actual) and nrows==18000
    for r in expected:
        key=int(r["seed"]),r["policy"],r["mode"],float(r["level"]),int(r["band"])
        n,k=actual[key]
        assert n==int(r["denominator"]) and k==int(r["successes"]) and near(k/n,float(r["rate"]))
    return {"episode_rows":nrows,"rates_checked":len(actual)}


def recompute_course(root,stage,increment,bin_width):
    d=root/"results"/f"v5_{stage}"
    records=load(d/"course_comparison.json")
    doses=csv_rows(d/"training_exposure.csv")
    course={}
    for run in records:
        label,seed=run["label"],run["seed"]
        src=root/"training/diagnostic"/label/str(seed)/"course_updates.jsonl"
        course[label]=[json.loads(s) for s in src.read_text().splitlines()]
    counts=0
    comparisons=[]
    for run in records:
        label=run["label"]
        schedule=course[label]
        assert len(schedule)==1001
        if run["group"] in ("B1","B2"):
            opposite="B1" if run["group"]=="B2" else "B2"
            paired=course.get(f"{opposite}_{run['seed']}")
        else:
            paired=None
        splits=sum(max(r["caps"])-min(r["caps"])>=increment-2e-6 for r in schedule[:-1])
        assert splits==run["split_updates"] and near(splits/1000,run["split_fraction"])
        assert near(max(max(r["caps"])-min(r["caps"]) for r in schedule),run["maximum_spread"])
        if paired is not None:
            distinct=[sum(abs(x["caps"][i]-y["caps"][i])>=increment-2e-6
                          for x,y in zip(schedule[:-1],paired[:-1],strict=True)) for i in range(3)]
            assert distinct==run["different_from_other_by_band"]
        else:
            assert run["different_from_other_by_band"] is None
        bins=defaultdict(lambda:[0,0,0,0,0,0,0.,0.,0.,0])
        cross=[0,0,0]
        with gzip.open(d/"episode_exposure"/f"{label}.csv.gz","rt",newline="") as stream:
            for r in csv.DictReader(stream):
                counts+=1
                band=int(r["speed_bin"])
                a=float(r["amplitude"])
                applied=r["experienced_force"]=="True"
                planned=r["planned_push"]=="True"
                peak=float(r["peak_abs_force_N"])
                i=math.floor((a+1e-7)/bin_width) if planned else -1
                j=int(peak//50) if applied else -1
                item=bins[band,i,j]
                fields=(1,planned,applied,r["failed_before_push"]=="True",r["recovered"]=="True",
                        r["course_success"]=="True",a if applied else 0,peak,abs(float(r["actual_impulse_Ns"])),
                        applied and a>=4.5)
                for k,v in enumerate(fields):
                    item[k]+=v
                completed=int(r["control_step"])
                start=completed-int(r["steps"])
                assert start>=0
                sample=max(0,(start-1)//24)
                current=schedule[sample]
                assert int(r["episode_version"])==current["version"] and near(float(r["cap_at_episode_start"]),current["caps"][band])
                if paired is not None and applied:
                    splitter=current if run["group"]=="B2" else paired[sample]
                    if max(splitter["caps"])-min(splitter["caps"])>=increment-2e-6 and a>paired[sample]["caps"][band]+2e-6:
                        cross[band]+=1
        expected=[r for r in doses if r["label"]==label]
        assert len(expected)==len(bins)
        for r in expected:
            obs=bins[int(r["band"]),int(r["a_bin"]),int(r["peak_N_bin_50"])]
            keys=("episodes","planned","exposed","early_failures","recovered","success","actual_amplitude_sum",
                  "peak_N_sum","abs_impulse_Ns_sum","strong_exposed")
            assert all(near(a,float(r[k])) for a,k in zip(obs,keys,strict=True))
        assert cross==run["actual_exposures_outside_pair_cap_by_band"]
        comparisons.append({"label":label,"split_updates":splits,"exposed":sum(s[2] for s in bins.values()),
                            "outside_paired_cap_by_band":cross})
    return {"checked_course_histories":len(course),"checked_exposure_episode_rows":counts,"verified":comparisons}


def formal(root):
    expected=csv_rows(root/"results/v5/summary/paired.csv")
    pred={}
    nrows=0
    cases=load(root/"configs/v5_formal_manifest.json")["flat"]["cases"]
    terminal=load(root/"results/v5_formal_terminal.json")
    seed_gate=load(root/"results/v5_base_gate.json")
    wanted={(r["group"],r["seed"]) for r in terminal["records"] if r["evaluable"]}
    for f in sorted((root/"results/v5/formal").glob("*/*/*_flat.csv")):
        seed=int(f.parent.name)
        arm=f.parent.parent.name.split("_")[0]
        rows=csv_rows(f)
        assert len(rows)==len(cases)==360
        nrows+=len(rows)
        bands=defaultdict(list)
        for row,case in zip(rows,cases,strict=True):
            band,amp=int(row["speed_bin"]),float(row["push_amplitude_a"])
            assert (row["pair_id"],band,amp)==(case["pair_id"],case["speed_bin"],case["a"])
            if amp in (3,4.5,6):
                recovered=row["recovered"]=="True" and row["survived"]=="True"
                assert recovered==(row["recovered_and_survived"]=="True")
                bands[band,amp].append(recovered)
        values=[]
        for band in range(3):
            assert all(len(bands[band,level])==20 for level in (3,4.5,6))
            values.append((mean(bands[band,3])+2*mean(bands[band,4.5])+mean(bands[band,6]))/4)
        pred[arm,seed]={ "strong_recovered_survived_auc":mean(values),
                         "worst_band_strong_recovered_survived_auc":min(values)}
    assert set(pred)==wanted and len(pred)==terminal["evaluable_models"]
    pairs=(("B0","BASE"),("B0","C0"),("B1","BASE"),("B1","C0"),("B1","B0"),
           ("B2","BASE"),("B2","C0"),("B2","B1"),("C0","BASE"))
    metrics=("strong_recovered_survived_auc","worst_band_strong_recovered_survived_auc")
    reported={(r["comparison"],r["metric"]):r for r in expected if r["metric"] in metrics}
    assert len(reported)==len(pairs)*len(metrics)
    t95={1:12.7062047364,2:4.3026527297,3:3.1824463053,4:2.7764451052,5:2.5705818356}
    matches=[]
    for a,b in pairs:
        for kind in metrics:
            r=reported[f"{a}-{b}",kind]
            seeds=[s for s in seed_gate["eligible"] if (a,s) in pred and (b,s) in pred]
            assert seeds==json.loads(r["seeds"])
            observed=[pred[a,s][kind]-pred[b,s][kind] for s in seeds]
            assert len(observed)==int(r["n_seeds"])
            assert all(near(x,y) for x,y in zip(observed,json.loads(r["seed_scores"]),strict=True))
            if observed:
                assert near(mean(observed),float(r["mean"]))
            sd=stdev(observed) if len(observed)>1 else None
            if sd is not None:
                assert near(sd,float(r["sd"]))
                radius=t95[len(observed)-1]*sd/math.sqrt(len(observed))
                assert near(mean(observed)-radius,float(r["ci_low"]))
                assert near(mean(observed)+radius,float(r["ci_high"]))
            else:
                assert all(r[k]=="" for k in ("sd","ci_low","ci_high"))
            matches.append({"comparison":r["comparison"],"metric":kind,"seeds":seeds,"deltas":observed})
    return {"flat_episode_rows":nrows,"verified_matches":matches}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.root
    config=load(root/"configs/v5.json")
    choice=load(root/"configs/v5_course_locked.json")
    result={"calibration":calibration(root),"courses":{}}
    for stage in ("dev","formal"):
        if (root/"results"/f"v5_{stage}"/"course_comparison.json").exists():
            result["courses"][stage]=recompute_course(root,stage,choice["frozen_course"]["increment"],
                                                      config["mechanism_gate"]["dose_bin_width"])
    path=root/"results/v5/summary/paired.csv"
    if path.exists():
        result["formal"]=formal(root)
    a.output.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print("Verified calibration",result["calibration"],"course stages",list(result["courses"]),
          "formal flat rows",result.get("formal",{}).get("flat_episode_rows",0))


if __name__=="__main__":
    main()

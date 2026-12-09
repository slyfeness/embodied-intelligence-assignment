"""Estimate predeclared V6 contrasts at the independent training-seed level."""
import math

from scipy.stats import t

from go1study.project import ROOT,load_json,write_json
from tools.v2_stats import dump
from tools.v4_aggregate import model_rows
from tools.v5_aggregate import describe, PRIMARY, WORST
from tools.v6_eval import case_path
from tools.v6_plan import arms

PAIRS=[("D2","B1"),("D2","BASE"),("D2","B0"),("D0","B1"),("D1","D0"),("D2","D0"),("D2","D1")]
METRICS=(PRIMARY,WORST,"low_strong_recovered_survived_auc","mid_strong_recovered_survived_auc",
         "high_strong_recovered_survived_auc","normal_success","normal_rmse","strong_rmse",
         "strong_action_delta","strong_roll_rms","strong_pitch_rms","rough_task_success","ood_task_success")


def pvalue(summary):
    n=summary["n_seeds"]
    sd=summary["sd"]
    mean=summary["mean"]
    if n<2:
        return None
    if sd==0:
        return 1. if mean==0 else 0.
    return float(2*t.sf(abs(mean)*math.sqrt(n)/sd,n-1))


def holm(records):
    ordered=sorted((r for r in records if r["p_value"] is not None),key=lambda r:r["p_value"])
    prior=0.
    for j,r in enumerate(ordered):
        prior=max(prior,min(1.,(len(ordered)-j)*r["p_value"]))
        r["p_value_holm"]=prior


def run():
    base=load_json(ROOT/"results/v6_base_gate.json")
    terminal=load_json(ROOT/"results/v6_formal_terminal.json")
    groups=["BASE",*arms("formal")]
    extra=[("D2","B1-P"),("B1-P","B1")] if "B1-P" in groups else []
    spec=load_json(ROOT/"configs/v4.json")|{"groups":groups}
    output=ROOT/"results/v6/summary"
    output.mkdir(parents=True,exist_ok=True)
    models,cells=model_rows(ROOT/"results/v6/formal",case_path("formal"),base,spec,terminal)
    assert len(models)==terminal["evaluable_models"]
    assert sum(row["episodes"] for row in cells)==440*len(models)
    lookup={(m["group"],m["seed"]):m for m in models}
    by_group=[]
    contrasts=[]
    for metric in METRICS:
        for name in groups:
            vals=[row[metric] for row in models if row["group"]==name and row[metric] is not None]
            by_group.append({"group":name,"metric":metric,**describe(vals)})
        for a,b in PAIRS+extra:
            seeds=[s for s in base["eligible"] if (a,s) in lookup and (b,s) in lookup
                   and lookup[a,s][metric] is not None and lookup[b,s][metric] is not None]
            delta=[lookup[a,s][metric]-lookup[b,s][metric] for s in seeds]
            observed=describe(delta)
            contrasts.append({"comparison":f"{a}-{b}","metric":metric,"seeds":seeds,**observed,
                              "primary":metric==PRIMARY and (a,b)==("D2","B1"),
                              "p_value":pvalue(observed),"p_value_holm":None})
    holm([r for r in contrasts if not r["primary"] and r["metric"] in (PRIMARY,WORST)])
    primary=next(r for r in contrasts if r["primary"])
    dump(output/"models.csv",models)
    dump(output/"cells.csv",cells)
    dump(output/"groups.csv",by_group)
    dump(output/"paired.csv",contrasts)
    write_json(output/"primary_comparison.json",primary)
    return models,cells,contrasts

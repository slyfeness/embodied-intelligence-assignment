"""V5 formal evaluation metrics and matched training-seed contrasts."""
from statistics import mean

from go1study.project import ROOT, load_json, write_json
from tools.v2_stats import dump, interval, load_csv
from tools.v4_aggregate import model_rows
from tools.v4_eval import SPEC as V4
from tools.v5_eval import case_path
from tools.v5_gates import GROUPS

OUT=ROOT/"results/v5/summary"
PRIMARY="strong_recovered_survived_auc"
WORST="worst_band_strong_recovered_survived_auc"
PAIRS=(("B0","BASE"),("B0","C0"),("B1","BASE"),("B1","C0"),("B1","B0"),("B2","BASE"),("B2","C0"),("B2","B1"),("C0","BASE"))
STATS=(PRIMARY,WORST,"low_strong_recovered_survived_auc","mid_strong_recovered_survived_auc",
       "high_strong_recovered_survived_auc","normal_success","normal_rmse","strong_rmse","recovery_auc",
       "strong_recovery_and_survival_rate","recovery_time_s_when_recovered","post_push_fixed_window_rmse",
       "pre_push_failure","strong_pre_push_failure","conditional_recovery","strong_conditional_recovery",
       "strong_action_delta","strong_roll_rms","strong_pitch_rms","strong_paired_rmse_penalty",
       "strong_paired_task_drop","rough_task_success","ood_task_success")


def describe(data):
    if not data:
        return {"n_seeds":0,"mean":None,"sd":None,"ci_low":None,"ci_high":None,"seed_scores":[]}
    return interval(data)


def run():
    gate=load_json(ROOT/"results/v5_base_gate.json")
    terminal=load_json(ROOT/"results/v5_formal_terminal.json")
    spec=load_json(V4)|{"groups":GROUPS}
    models,cells=model_rows(ROOT/"results/v5/formal",case_path("formal"),gate,spec,terminal)
    for model in models:
        seed,group=model["seed"],model["group"]
        arm=group if group=="BASE" else f"{group}_{seed}"
        step=spec["base_updates"] if group=="BASE" else spec["stage2_updates"]
        frame=load_csv(ROOT/"results/v5/formal"/arm/str(seed)/f"{step:04d}_flat.csv")
        positive=[r for r in frame if float(r["push_amplitude_a"]) in spec["primary_amplitudes"]]
        successes=[r for r in positive if r["recovery_time_s"]]
        stable=[r for r in positive if r["pre_push_stable"]=="True"]
        strong=[r for r in cells if (r["group"],r["seed"],r["scene"])==(group,seed,"flat")
                and r["a"] in spec["primary_amplitudes"]]
        assert len(positive)==180 and len(strong)==9
        model.update(strong_recovery_and_survival_rate=mean(r["recovered_and_survived"]=="True" for r in positive),
                     recovery_time_s_when_recovered=mean(float(r["recovery_time_s"]) for r in successes) if successes else None,
                     recovered_count_for_time=len(successes),
                     post_push_fixed_window_rmse=mean(float(r["post_push_fixed_window_rmse"]) for r in positive),
                     strong_pre_push_failure=mean(r["failed_before_push"]=="True" for r in positive),
                     strong_conditional_recovery=mean(r["recovered"]=="True" for r in stable) if stable else None,
                     strong_conditional_denominator=len(stable),
                     strong_paired_rmse_penalty=mean(c["paired_rmse_increase"] for c in strong),
                     strong_paired_task_drop=mean(c["paired_task_drop"] for c in strong))
        bands=[model[f"{x}_strong_recovered_survived_auc"] for x in ("low","mid","high")]
        model["worst_bands"]=[i for i,a in enumerate(bands) if abs(a-min(bands))<1e-12]
    assert len(models)==terminal["evaluable_models"] and sum(r["episodes"] for r in cells)==len(models)*440
    keys={(m["group"],m["seed"]):m for m in models}
    groups=[]
    contrasts=[]
    for metric in STATS:
        for group in GROUPS:
            values=[m[metric] for m in models if m["group"]==group and m[metric] is not None]
            groups.append({"group":group,"metric":metric,**describe(values)})
        for a,b in PAIRS:
            paired=[s for s in gate["eligible"] if (a,s) in keys and (b,s) in keys
                    and keys[a,s][metric] is not None and keys[b,s][metric] is not None]
            contrasts.append({"comparison":f"{a}-{b}","metric":metric,"seeds":paired,
                              **describe([keys[a,s][metric]-keys[b,s][metric] for s in paired])})
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/"models.csv",models)
    dump(OUT/"cells.csv",cells)
    dump(OUT/"groups.csv",groups)
    dump(OUT/"paired.csv",contrasts)
    write_json(OUT/"primary_comparison.json",next(x for x in contrasts if x["comparison"]=="B2-B1" and x["metric"]==PRIMARY))
    return models,groups,contrasts


if __name__=="__main__":
    run()

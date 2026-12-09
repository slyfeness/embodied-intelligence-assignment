"""Independently aggregate the locked V7 cohorts and check the adaptive arms gate."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from go1study.project import ROOT, load_json, write_json
from tools.v7_capability import SEEDS, boolean, matched, read_rows, sha, write_rows

AMPS=(0.,.6,1.5,3.,4.5,6.)
STRONG=(3.,4.5,6.)
ARMS=("C0","B1","D0","D1","D2","A1","A2")


def avg(numbers):
    values=list(numbers)
    return float(np.mean(values)) if values else None


def auc(values):
    return (values[3.]+2*values[4.5]+values[6.])/4


def groups(data, keys):
    result=defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def load_run(path):
    receipt=load_json(path/"receipt.json")
    assert all(sha(path/name)==value for name,value in receipt["sha256"].items()), path
    episodes=read_rows(path/"episodes.csv")
    assert len(episodes)==receipt["episodes"]
    return receipt, episodes


def compare(episodes):
    out=[]
    for (band,),rows in sorted(groups(episodes,("speed_bin",)).items()):
        frozen={(r["pair_id"],float(r["push_amplitude_a"])):r for r in rows}
        assert len(frozen)==len(rows)
        amplitudes=sorted({a for _,a in frozen})
        keys=sorted({pair for pair,_ in frozen})
        for a in amplitudes:
            assert all((p,a) in frozen for p in keys)
        nominal=[frozen[k,0] for k in keys]
        n=len(keys)
        strict=avg(boolean(r,"virtual_stable") and boolean(r,"survived") for r in nominal)
        metric=dict(band=int(band),n=n,ordinary=avg(boolean(r,"task_success") for r in nominal),
                    strict=strict,normal_rmse=avg(float(r["fixed_horizon_rmse"]) for r in nominal),
                    nominal_survived=avg(boolean(r,"survived") for r in nominal))
        recovery={}
        loss={}
        reverse={}
        for a in amplitudes[1:]:
            joined=[matched(frozen[k,0],frozen[k,a]) for k in keys]
            recovery[a]=avg(y for _,y in joined)
            loss[a]=avg(x==1 and y==0 for x,y in joined)
            reverse[a]=avg(x==0 and y==1 for x,y in joined)
            assert np.isclose(loss[a]-reverse[a],strict-recovery[a])
            metric.update({f"recovery_a{a}":recovery[a],f"loss_a{a}":loss[a],f"reverse_a{a}":reverse[a]})
        if set(STRONG)<=set(recovery):
            metric.update(strong_auc=auc(recovery),strong_gross_loss=auc(loss),strong_reverse=auc(reverse),
                          strong_net_loss=auc(loss)-auc(reverse))
        out.append(metric)
    return out


def replay(results, summary):
    replay_root=results/"paired_replay"
    rows=[]
    reps=[]
    attribution=[]
    for seed in SEEDS:
        folder=replay_root/str(seed)
        receipt, ep=load_run(folder)
        assert len(ep)==100 and not receipt["smoke"] and receipt["optimizer_updates"]==0
        rows.extend(dict(seed=seed,**item) for item in compare(ep))
        aa=read_rows(folder/"diagnostics.csv")
        pp={int(e["episode"]):e for e in ep}
        for row in aa:
            value=pp[int(row["episode"])]
            a=float(row["amplitude"])
            had_window=boolean(value,"recovered" if a else "virtual_stable")
            if not boolean(value,"survived"):
                stop="numerical" if row["stop"]=="NUMERICAL" else "physical_fall"
            elif had_window:
                stop="passed"
            elif int(row["window_attitude_only_violations"])==int(row["window_both_violations"])==0:
                stop="velocity_only"
            elif int(row["window_velocity_only_violations"])==int(row["window_both_violations"])==0:
                stop="attitude_only"
            else:
                stop="both_thresholds_crossed"
            attribution.append(dict(seed=seed,episode=row["episode"],pair_id=row["pair_id"],amplitude=a,
                observed_outcome=stop,window_longest_stable_s=row["window_longest_stable_s"],
                window_velocity_only_violations=row["window_velocity_only_violations"],
                window_attitude_only_violations=row["window_attitude_only_violations"],
                window_both_violations=row["window_both_violations"]))
        ra, a=load_run(folder/"repeat_a")
        rb, b=load_run(folder/"repeat_b")
        assert len(a)==len(b)==8 and ra["sha256"]["cases.json"]==rb["sha256"]["cases.json"]
        old={(r["pair_id"],r["push_amplitude_a"]):r for r in ep}
        for x,y in zip(a,b,strict=True):
            signature=(x["pair_id"],x["push_amplitude_a"])
            assert signature==(y["pair_id"],y["push_amplitude_a"])
            z=old[signature]
            outcome=lambda r:boolean(r,"virtual_stable" if not float(r["push_amplitude_a"]) else "recovered") and boolean(r,"survived")
            samples=[outcome(r) for r in (z,x,y)]
            rmses=[float(r["fixed_horizon_rmse"]) for r in (z,x,y)]
            reps.append(dict(seed=seed,pair_id=x["pair_id"],amplitude=x["push_amplitude_a"],main=samples[0],
                repeat_a=samples[1],repeat_b=samples[2],within_repeat_flip=samples[1]!=samples[2],
                main_to_repeat_any_flip=len(set(samples))>1,exact_shape_rmse_diff=abs(rmses[1]-rmses[2]),
                rmse_max_range=max(rmses)-min(rmses)))
    write_rows(summary/"replay_metrics.csv",rows)
    write_rows(summary/"replay_window_failures.csv",attribution)
    write_rows(summary/"repeatability.csv",reps)
    return rows,attribution,reps


def controls(results,summary,strict=False):
    rows=[]
    exposures=[]
    root=results/"controlled_training"
    if not root.is_dir():
        return rows,exposures
    namelists=sorted(x for x in root.iterdir() if x.is_dir())
    for folder in namelists:
        arm,seed=folder.name.split("_")
        assert arm in ARMS
        history=(ROOT/"logs/diagnostic"/folder.name/seed)
        proof=load_json(history/"receipt.json")
        if any(not (folder/f"{n:04d}"/"receipt.json").exists() for n in (0,100,250)):
            if strict:
                raise ValueError(f"Incomplete evaluation {folder}")
            continue
        assert proof["completed_updates"]==250 and proof["environment_steps"]==250*4096*24
        assert proof["actual_learning_rate"]==3e-5
        for n in (0,100,250):
            receipt, episodes=load_run(folder/f"{n:04d}")
            assert len(episodes)==360 and receipt["checkpoint_sha256"]==proof["checkpoint_hashes"][str(n)]
            if n==0:
                origin=results/"shared_initial_probes"/seed/"development_evaluation"/"receipt.json"
                parent=load_json(origin)
                assert sha(origin)==receipt["reused_evaluation_receipt_sha256"]
                assert parent["sha256"]==receipt["sha256"]
            rows.extend(dict(arm=arm,seed=int(seed),update=n,**r) for r in compare(episodes))
        effective=load_json(history/"effective_configuration.json")
        assert effective["source_model_sha256"]==load_json(history/"initialization.json")["baseline_sha256"]
        assert effective["rsl_rl"]["num_steps_per_env"]==24
        assert proof["condition"]["environments"]==4096 and proof["condition"]["epochs"]==5
        assert effective["rsl_rl"]["algorithm"]["clip_param"]==.2
        exposures.extend(exposure(arm,int(seed),history,proof))
    if rows:
        write_rows(summary/"controlled_metrics.csv",rows)
        write_rows(summary/"controlled_exposure.csv",exposures)
        overall=[]
        for (arm,seed,update),bands in sorted(groups(rows,("arm","seed","update")).items()):
            assert len(bands)==3
            overall.append(dict(arm=arm,seed=seed,update=update,
                overall_strong_auc=avg(r["strong_auc"] for r in bands),
                worst_band_strong_auc=min(r["strong_auc"] for r in bands),
                ordinary_success=avg(r["ordinary"] for r in bands),
                strict_no_push=avg(r["strict"] for r in bands),
                normal_rmse=avg(r["normal_rmse"] for r in bands),
                mean_net_loss=avg(r["strong_net_loss"] for r in bands)))
        write_rows(summary/"controlled_overall.csv",overall)
    return rows,exposures


def exposure(arm,seed,folder,proof):
    import gzip
    import json
    from collections import Counter
    cells=defaultdict(Counter)
    def episode(b,n,a,planned,exposed,peak,impulse):
        x=cells[b]
        x.update(starts=1,steps=n,planned=int(planned),exposed=int(exposed),peak_sum=float(peak),
                 impulse_sum=abs(float(impulse)),strong_planned=int(planned and a>=3),
                 strong_exposed=int(exposed and a>=3),higher_exposed=int(exposed and a>=4.5),
                 absolute_amplitude=float(a))
    with gzip.open(folder/"episodes.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            episode(r["speed_bin"],r["steps"],r["amplitude"],r["planned_push"],r["experienced_force"],
                    r["peak_abs_force_N"],r["actual_impulse_Ns"])
    open_=load_json(folder/"right_censored.json")
    fields=open_["fields"]
    for i,b in enumerate(fields["study_bin"]):
        forces=open_["force_N"].get(str(i),[])
        episode(b,fields["study_elapsed"][i],fields["pert_mag"][i],fields["study_planned"][i],
                fields["study_exposed"][i],max(map(abs,forces),default=0),.02*sum(forces))
    total = sum(x["steps"] for x in cells.values())
    assert total==proof["environment_steps"]
    starts=sum(x["starts"] for x in cells.values())
    flag=(folder/"numerical_anomaly.json").exists()
    return [dict(arm=arm,seed=seed,band=b,starts=x["starts"],start_share=x["starts"]/starts,steps=x["steps"],
                 control_step_share=x["steps"]/total,planned=x["planned"],exposed=x["exposed"],
                 strong_planned=x["strong_planned"],strong_exposed=x["strong_exposed"],higher_exposed=x["higher_exposed"],
                 peak_sum=x["peak_sum"],impulse_sum=x["impulse_sum"],
                 mean_amplitude=x["absolute_amplitude"]/x["starts"],wall_seconds=proof["wall_seconds"],
                 probe_seconds=proof["probe_wall_seconds"],probe_steps=proof["probe_environment_steps"],
                 training_numerical_alert=flag)
            for b,x in sorted(cells.items())]


def gates(results,summary,replays,controls_):
    ccr=read_rows(results/"learnability_analysis/per_seed_correlations.csv")
    d0=[r for r in ccr if r["arm"]=="D0" and r["band"]=="all" and r["split"]!="full"]
    by_seed=[]
    for (seed,),d in sorted(groups(d0,("seed",)).items()):
        values=[float(r["spearman"]) for r in d if r["spearman"]]
        assert len(d)==6
        by_seed.append(dict(seed=int(seed),spearman_splits=values,majority_positive=sum(v>0 for v in values)>3,
                            median=float(np.median(values))))
    median=float(np.median([r["median"] for r in by_seed]))
    positive=sum(row["majority_positive"] for row in by_seed)
    d2=dict(seed_split_estimates=by_seed,median_of_seed_medians=median,positive_seed_majorities=positive,
            add=positive>=4 and median>=.15)
    vs=read_rows(results/"capability_audit/per_seed_capability_profile.csv")
    base=[r for r in vs if r["group"]=="BASE"]
    hi=avg(float(r["strict_no_push"]) for r in base if r["speed_bin"]=="2")
    lower=avg(float(r["strict_no_push"]) for r in base if r["speed_bin"] in ("0","1"))
    m1=lower-hi>=.20
    result={"d2":d2,"m1":{"base_high_strict":hi,"base_low_mid_strict":lower,"material_high_gap":m1}}
    if replays:
        result["m1"]["replay_high_strict"]=avg(r["strict"] for r in replays)
    c0=[r for r in controls_ if r["arm"]=="C0" and r["band"]==2]
    if c0:
        changes=[]
        for (seed,), data in sorted(groups(c0,("seed",)).items()):
            by_time={r["update"]:r for r in data}
            changes.append(dict(seed=seed,**{n:by_time[250][n]-by_time[0][n] for n in ("strict","strong_auc","normal_rmse","strong_net_loss")}))
        assert len(changes)==2
        avg_strict=avg(r["strict"] for r in changes)
        avg_recovery=avg(r["strong_auc"] for r in changes)
        m3=avg_strict>=.10-1e-12 and avg_recovery>=.05-1e-12 and all(r["strict"]>=0 and r["strong_auc"]>=0 for r in changes)
        result["m3"]={"c0_high_per_seed_changes":changes,"mean_strict_change":avg_strict,
                      "mean_recovery_change":avg_recovery,"material_motion_control":m3,"add_A1":m1 and m3}
    if {r["arm"] for r in controls_}>={"D1","A1"}:
        shifts=[]
        high=[r for r in controls_ if r["arm"] in ("A1","D1") and r["band"]==2 and r["update"]==250]
        for (seed,),data in sorted(groups(high,("seed",)).items()):
            by_arm={r["arm"]:r for r in data}
            shifts.append(dict(seed=seed,strict=by_arm["A1"]["strict"]-by_arm["D1"]["strict"],
                              strong_auc=by_arm["A1"]["strong_auc"]-by_arm["D1"]["strong_auc"]))
        clear=all(r["strict"]>=0 and r["strong_auc"]>=0 for r in shifts) and avg(r["strict"] for r in shifts)>=.10-1e-12 and avg(r["strong_auc"] for r in shifts)>=.05-1e-12
        result["m4"]={"A1_minus_D1":shifts,"A1_material_and_consistent":clear,
                      "add_A2":result["m3"]["material_motion_control"] and not clear}
    write_json(summary/"gates.json",result)
    return result


def run(results,strict):
    out=results/"summary"
    out.mkdir(parents=True,exist_ok=True)
    histories=read_rows(results/"capability_audit/per_seed_capability_profile.csv")
    aggregates=[dict(group=key[0],band=int(key[1]),n_seeds=len(data),
                     **{k:avg(float(r[k]) for r in data) for k in ("ordinary_no_push","strict_no_push","strong_auc","fixed_rmse_no_push")})
                for key,data in sorted(groups(histories,("group","speed_bin")).items())]
    write_rows(out/"historical_capability.csv",aggregates)
    available=(results/"paired_replay"/str(SEEDS[-1])/"repeat_b/receipt.json").exists()
    if strict:
        assert available
    replays,_,_=replay(results,out) if available else ([],[],[])
    control,_=controls(results,out,strict)
    decisions=gates(results,out,replays,control)
    print(decisions,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--strict",action="store_true")
    args=ap.parse_args()
    run(args.results,args.strict)

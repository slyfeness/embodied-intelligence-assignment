"""Recompute V4 flat, transfer, exposure and matched-seed contrasts."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from go1study.project import ROOT, digest, load_json, write_json
from tools.v2_stats import dump, interval, load_csv, metrics
from tools.v3_stats import calculate, evaluate_csv
from tools.v4_protocol import auc

PAIRS=(("C0","BASE"),("B0","BASE"),("B0","C0"),("B1","B0"),("B2","B1"),("B2","B3"),("B2","BASE"))


def amplitude_auc(cells, field, amplitudes):
    return mean(auc({r["a"]:r[field] for r in cells if r["band"]==band},amplitudes) for band in range(3))


def verify_rows(path, cases, sig):
    evidence=load_json(path.with_suffix(".json"))
    rows=load_csv(path)
    assert evidence["manifest_sha256"]==sig and len(rows)==len(cases)==evidence["rows"]
    assert evidence["rows_sha256"]==digest(path)
    for r, c in zip(rows,cases):
        assert int(r["episode"])==c["episode"] and int(r["speed_bin"])==c["speed_bin"]
        assert float(r["push_amplitude_a"])==c["a"]
    return rows,evidence


def model_rows(evaluations, final_manifest, gate, spec, terminal):
    cohort=load_json(final_manifest)
    sig=digest(final_manifest)
    rows=[]
    cells=[]
    audited={(r["group"],r["seed"]):r for r in terminal["records"]}
    for seed in gate["eligible"]:
        for group in spec["groups"]:
            status=audited[group,seed]
            if not status["evaluable"]:
                continue
            label=group if group=="BASE" else f"{group}_{seed}"
            step=spec["base_updates"] if group=="BASE" else spec["stage2_updates"]
            directory=evaluations/label/str(seed)
            key={"seed":seed,"group":group}
            flat=directory/f"{step:04d}_flat.csv"
            raw,proof=verify_rows(flat,cohort["flat"]["cases"],sig)
            assert proof["native_backend"]=="warp"
            spot=evaluate_csv(flat,cohort["flat"]["cases"],sig)
            row=key|{"training_status":status["status"]}|calculate(spot,spec["motion_gate"])
            for band,band_name in enumerate(("low","mid","high")):
                rates={r["a"]:r["recovery_and_survival"] for r in spot if r["band"]==band}
                row[f"{band_name}_strong_recovered_survived_auc"]=auc(rates,spec["primary_amplitudes"])
            band_areas=[row[f"{key}_strong_recovered_survived_auc"] for key in ("low","mid","high")]
            row["strong_recovered_survived_auc"]=mean(band_areas)
            row["worst_band_strong_recovered_survived_auc"]=min(band_areas)
            row["v2_v3_common_recovery_auc"]=amplitude_auc(spot,"recovery",(1.5,3.0,4.5))
            row["high_speed_strong_recovery_rate"]=mean(r["recovery"] for r in spot if r["band"]==2 and r["a"] in spec["primary_amplitudes"])
            row["strong_action_delta"]=mean(r["action_delta"] for r in spot if r["a"] in spec["primary_amplitudes"])
            row["strong_roll_rms"]=mean(r["roll_rms"] for r in spot if r["a"] in spec["primary_amplitudes"])
            row["strong_pitch_rms"]=mean(r["pitch_rms"] for r in spot if r["a"] in spec["primary_amplitudes"])
            row["strong_rmse"]=mean(r["rmse"] for r in spot if r["a"] in spec["primary_amplitudes"])
            row["flat_rows_sha256"]=proof["rows_sha256"]
            cells.extend(key|{"scene":"flat"}|r for r in spot)
            for scene in ("rough","ood"):
                target=directory/f"{step:04d}_{scene}.csv"
                dst,extra=verify_rows(target,cohort[scene]["cases"],sig)
                assert extra["checkpoint_sha256"]==proof["checkpoint_sha256"]
                assert extra["native_backend"]==("jax" if scene=="rough" else "warp")
                collection={band:[r for r in dst if int(r["speed_bin"])==band]
                            for band in sorted({int(r["speed_bin"]) for r in dst})}
                bands=[key|{"scene":scene,"band":band,"a":0}|metrics(items) for band,items in collection.items()]
                row[f"{scene}_task_success"]=mean(r["task_success"] for r in bands)
                row[f"{scene}_rows_sha256"]=extra["rows_sha256"]
                cells.extend(bands)
            rows.append(row)
    return rows,cells


def summarize(rows,output,spec):
    models={(r["group"],r["seed"]):r for r in rows}
    seeds=sorted({r["seed"] for r in rows})
    groups=spec["groups"]
    fields=("strong_recovered_survived_auc","low_strong_recovered_survived_auc","mid_strong_recovered_survived_auc",
            "high_strong_recovered_survived_auc","worst_band_strong_recovered_survived_auc",
            "recovery_auc","normal_success","normal_rmse",
            "worst_band_recovery","high_speed_strong_recovery_rate","strong_action_delta",
            "strong_roll_rms","strong_pitch_rms","strong_rmse","pre_push_failure","rough_task_success","ood_task_success")
    group_summary=[]
    pairs=[]
    empty={"n_seeds":0,"mean":None,"sd":None,"ci_low":None,"ci_high":None,"seed_scores":[]}
    for key in fields:
        for name in groups:
            values=[models[name,i][key] for i in seeds if (name,i) in models]
            group_summary.append({"group":name,"metric":key,**(interval(values) if values else empty)})
        for a,b in PAIRS:
            matched=[i for i in seeds if (a,i) in models and (b,i) in models]
            paired=[models[a,seed][key]-models[b,seed][key] for seed in matched]
            pairs.append({"comparison":f"{a}-{b}","metric":key,"seeds":matched,**(interval(paired) if paired else empty)})
    dump(output/"formal_models.csv",rows)
    dump(output/"formal_groups.csv",group_summary)
    dump(output/"formal_paired_contrasts.csv",pairs)
    write_json(output/"primary_comparison.json",next(r for r in pairs if r["comparison"]=="B2-B1" and r["metric"]=="strong_recovered_survived_auc"))


def read_exposure(path):
    bins=defaultdict(lambda: [0,0,0,0.0,0.0])
    with gzip.open(path,"rt") as f:
        for r in map(json.loads,f):
            band=r["speed_bin"]
            bucket=int(r["amplitude"]/.3+1e-7) if r["planned_push"] else -1
            part=bins[band,bucket]
            part[0]+=1
            part[1]+=int(r["experienced_force"])
            part[2]+=int(r["failed_before_push"])
            part[3]+=abs(r["actual_impulse_Ns"])
            part[4]+=r["amplitude"]
    return [{"band":band,"amplitude_bucket":bin_index,"completed":n,"exposed":exposed,
             "pre_push_failures":early,"abs_impulse_Ns":total,"mean_amplitude_a":magnitude/n}
            for (band,bin_index),(n,exposed,early,total,magnitude) in sorted(bins.items())]


def exposure(ledger_root, output):
    rows=[]
    for path in sorted(ledger_root.glob("*/*/episodes.jsonl.gz")):
        label=path.parts[-3]
        seed=int(path.parts[-2])
        if not (path.parent/"receipt.json").exists():
            continue
        counts=read_exposure(path)
        rows.extend({"label":label,"seed":seed}|r for r in counts)
    if rows:
        dump(output/"training_exposure.csv",rows)


def summarize_motion_checkpoints(gate,spec,terminal,out):
    from tools.v4_gates import evaluated
    from tools.v3_stats import retreat
    rows=[]
    paths=[]
    by_label={r["label"]:r for r in terminal["records"]}
    for seed in gate["eligible"]:
        for group in spec["groups"]:
            if group=="BASE":
                continue
            label=f"{group}_{seed}"
            record=by_label[label]
            if not record["evaluable"]:
                rows.append({"group":group,"seed":seed,"first_failed_gate_update":None,
                             "first_sustained_failure_update":None,"initial_pass":None,"final_pass":False,
                             "all_updates_finite":False,"adjacent_probe_kl_max":None,
                             "final_cumulative_probe_kl":None,"final_executed_action_probe_change":None,
                             "status":record["status"]})
                continue
            checks=[]
            for step in spec["checkpoints"]:
                summary,_=evaluated("base",label,seed,step,True)
                row={"group":group,"seed":seed,"update":step,**summary}
                checks.append(row)
            paths.extend(checks)
            finding=retreat(checks)
            with (ROOT/"logs/diagnostic"/label/str(seed)/"ppo_updates.jsonl").open() as stream:
                optimizer=[json.loads(line) for line in stream]
            rows.append({"group":group,"seed":seed,"first_failed_gate_update":finding["first_failed_gate_update"],
                         "first_sustained_failure_update":finding["first_sustained_failure_update"],
                         "initial_pass":checks[0]["motion_pass"],"final_pass":checks[-1]["motion_pass"],
                         "all_updates_finite":all(x["finite_update"] for x in optimizer),
                         "adjacent_probe_kl_max":max((x["previous_to_current_kl_on_frozen_probe"] for x in optimizer
                                                     if x["previous_to_current_kl_on_frozen_probe"] is not None),default=None),
                         "final_cumulative_probe_kl":optimizer[-1]["base_to_current_kl_on_frozen_probe"],
                         "final_executed_action_probe_change":optimizer[-1]["clipped_probe_action_from_base_mean"],"status":record["status"]})
    if paths:
        dump(out/"formal_motion_checkpoints.csv",paths)
    dump(out/"formal_long_run_motion.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations",type=Path,default=ROOT/"results/v4/formal")
    parser.add_argument("--manifest",type=Path,default=ROOT/"configs/v4_formal_manifest.json")
    parser.add_argument("--gate",type=Path,default=ROOT/"results/v4_base_gate.json")
    parser.add_argument("--terminal",type=Path,default=ROOT/"results/v4_formal_terminal.json")
    parser.add_argument("--spec",type=Path,default=ROOT/"configs/v4.json")
    parser.add_argument("--output",type=Path,default=ROOT/"results/v4/summary")
    parser.add_argument("--skip-exposure",action="store_true")
    parser.add_argument("--dev-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.dev_only:
        spec=load_json(args.spec)
        terminal=load_json(args.terminal)
        rows,cells=model_rows(args.evaluations,args.manifest,load_json(args.gate),spec,terminal)
        assert len(rows)==terminal["evaluable_models"]
        summarize(rows,args.output,spec)
        dump(args.output/"formal_cells.csv",cells)
        summarize_motion_checkpoints(load_json(args.gate),spec,terminal,args.output)
        assert sum(r["episodes"] for r in cells)==len(rows)*440
        print("Formal models / episodes:",len(rows),len(rows)*440,flush=True)
    if not args.skip_exposure:
        exposure(ROOT/"logs/diagnostic",args.output)


if __name__=="__main__":
    main()

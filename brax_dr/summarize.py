"""Build tables and figures for the independent-seed acceptance study."""
import csv
from collections import defaultdict
from pathlib import Path
import shutil
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brax_dr.gate import summarize, write_csv
from brax_dr.train_native import ROOT, load_json, digest
from brax_diagnostics.plan import write_json

BASE=ROOT/"data"
OUTPUT=ROOT/"reports"
FIG=OUTPUT/"figures"
FORMAL=(101,202,303)
MOTION=("straight","turn","combined")
MEASURES=("survival_rate","success_rate","vx_rmse","yaw_rmse","actual_vx","actual_yaw","delta_heading_m",
          "roll_deg","pitch_deg","contact_transitions_after_2s","sustained_contact_seconds_median",
          "numerical")
DR_FIELDS=(
    ("floor_friction","Ground sliding friction"),
    ("all_link_mass_factor","Per-link mass factor"),
    ("torso_additive_mass_kg","Added torso mass (kg)"),
    ("torso_com_offset_m","Torso COM offset (m)"),
    ("joint_static_friction_factor","Joint static friction factor"),
    ("joint_armature_factor","Joint armature factor"),
    ("joint_qpos0_offset_rad","Joint qpos0 offset (rad)"),
)


def avg(rows,key):
    vals=[float(row[key]) for row in rows if row[key] is not None]
    return st.mean(vals) if vals else None


def percentages(rows):
    n=sum(r["episodes"] for r in rows)
    return dict(success_rate=sum(r["success"] for r in rows)/n,survival_rate=sum(r["survival"] for r in rows)/n)


def final_summaries(rows, seeds):
    summary=[]
    for seed in seeds:
        seed_path=BASE/f"seed_{seed}"
        proof=load_json(seed_path/"eval/100/INDEPENDENT_LOAD.json")
        final=[r for r in rows if r["seed"]==seed and r["percent"]==100]
        run=load_json(seed_path/"TRAINING_COMPLETE.json")
        by={motion:[r for r in final if r["motion"]==motion] for motion in MOTION}
        by.update(forward=[r for r in by["straight"] if r["vx"]>0],
                  backward=[r for r in by["straight"] if r["vx"]<0])
        rec=dict(seed=seed,formal=seed in FORMAL,conditions_passed=sum(r["passed"] for r in final),
                 straight_bins_passed=sum(r["passed"] for r in by["straight"]),
                 all_tests=sum(r["episodes"] for r in final),success_total=sum(r["success"] for r in final),
                 stops_numeric=sum(r["numerical"] for r in final),actual_env_steps=run["actual_env_steps"],
                 ppo_wall_seconds=run["ppo_wall_seconds"],total_wall_seconds=run["total_wall_seconds"],
                 ppo_gpu_hours=run["ppo_wall_seconds"]*4/3600,
                 native_parameter_leaves_equal=proof["checkpoint_leaves_equal"],
                 exact_deterministic_actions=proof["exact_deterministic_actions"],
                 independent_complete_replay=proof["complete_replay"],
                 acceptance="PASS" if all(r["passed"] for r in final) and proof["complete_replay"] else "FAIL")
        for motion,part in by.items():
            rec.update({f"{motion}_{k}":v for k,v in percentages(part).items()})
            rec.update({f"{motion}_{k}":avg(part,k) for k in MEASURES if k not in ("survival_rate","success_rate")})
            rec[f"{motion}_success_episodes"]=sum(r["success"] for r in part)
        summary.append(rec)
    return summary


def across_seed(rows,final,samples):
    output=[]
    for (p,vx,yaw),group in samples.items():
        assert tuple(sorted(r["seed"] for r in group))==tuple(sorted(FORMAL))
        for name in MEASURES:
            if name in ("success_rate","survival_rate"):
                values=[percentages([x])[name] for x in group]
            else:
                values=[r[name] for r in group]
            if any(v is None for v in values):
                m=sd=None
            else:
                m,sd=st.mean(values),st.stdev(values)
            output.append(dict(percent=p,vx=vx,yaw=yaw,metric=name,mean=m,sample_sd=sd,seed_count=3))
    base=[r for r in final if r["formal"]]
    assert len(base)==3
    for key in base[0]:
        if key in ("seed","formal") or key.startswith(("native_parameter","exact_","independent_","acceptance")):
            continue
        nums=[r[key] for r in base]
        m,sd=(None,None) if any(n is None for n in nums) else (st.mean(nums),st.stdev(nums))
        output.append(dict(percent=100,vx="all",yaw="all",metric=key,mean=m,sample_sd=sd,seed_count=3))
    return output


def training_curves(seeds, rows):
    fig,axs=plt.subplots(1,2,figsize=(13.3,5.2),dpi=120,layout="constrained")
    for seed in seeds:
        targets=[r for r in rows if r["seed"]==seed]
        fn=BASE/f"seed_{seed}"/"progress.jsonl"
        import json
        progress=[json.loads(line) for line in fn.read_text().splitlines()]
        a=[p["step"]/1e6 for p in progress]
        b=[p["eval/episode_reward"] for p in progress]
        axs[0].plot(a,b,"o-",label=str(seed))
        x=sorted({r["percent"] for r in targets})
        y=[percentages([r for r in targets if r["percent"]==p])["success_rate"] for p in x]
        axs[1].plot(x,y,"o-",label=str(seed))
    axs[0].set(xlabel="Environment interactions (millions)",ylabel="Official internal eval return",
               title="Brax evaluation under official randomization")
    axs[1].set(xlabel="Frozen checkpoint (% nominal budget)",ylabel="Tracking success",
               title="Fixed 13-condition nominal-physics assay",xticks=[25,50,75,100],ylim=(-.025,1.04))
    for ax in axs:
        ax.legend(title="Training seed")
        ax.grid(alpha=.24)
    fig.savefig(FIG/"learning_curves.png")
    plt.close(fig)


def speed_plot(seeds, rows):
    fig,axs=plt.subplots(1,2,figsize=(13.3,5.2),dpi=120,layout="constrained")
    colors=["#245e9b","#bd5a28","#418363"]
    for i,seed in enumerate(seeds):
        targets=sorted((r for r in rows if r["seed"]==seed and r["percent"]==100 and r["motion"]=="straight"),
                      key=lambda r:r["vx"])
        axs[0].plot([r["vx"] for r in targets],[r["actual_vx"] for r in targets],"o-",label=str(seed))
        targets_by_dir=[[r for r in targets if r["vx"]*sign>0] for sign in (1,-1)]
        for j,d in enumerate(targets_by_dir):
            axs[1].scatter([j+(i-1)*.08]*len(d),[r["vx_rmse"] for r in d],
                           label=str(seed) if j==0 else None,color=colors[i],s=30)
    axs[0].plot([-1.25,1.25],[-1.25,1.25],"--",color="#64707d",label="Target")
    axs[0].set(xlabel="Commanded vx (m/s)",ylabel="Measured mean body vx (m/s)",
               title="Six straight-line conditions, final checkpoints")
    axs[1].axhline(.25,linestyle="--",color="#64707d",label="Acceptance threshold")
    axs[1].set(xticks=[0,1],xticklabels=["Forward","Backward"],ylabel="Fixed-horizon vx RMSE (m/s)",
               title="Per-seed and per-speed tracking errors")
    for ax in axs:
        ax.legend()
        ax.grid(alpha=.24)
    fig.savefig(FIG/"speed_and_errors.png")
    plt.close(fig)


def distributions(seeds):
    fig,axes=plt.subplots(3,3,figsize=(13.3,8.8),dpi=120,layout="constrained")
    for seed in seeds:
        run=BASE/f"seed_{seed}"
        with np.load(run/"randomization_training.npz") as d:
            for ax,(field,title) in zip(axes.flat,DR_FIELDS):
                ax.hist(d[field].ravel(),bins=30,density=True,histtype="step",linewidth=1.5,label=str(seed))
                ax.set_title(title)
                ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(DR_FIELDS):]:
        ax.set_visible(False)
    axes.flat[0].legend(title="Training seed")
    fig.suptitle("Actual physics inputs to the official training wrapper")
    fig.savefig(FIG/"randomization_distributions.png")
    plt.close(fig)


def randomization_table(seeds):
    records=[]
    for seed in seeds:
        run=BASE/f"seed_{seed}"
        for group in ("training","official_internal_eval"):
            f=run/f"randomization_{group}.json"
            meta=load_json(f)
            assert meta["all_finite"] and meta["all_dynamic_link_masses_positive"]
            assert meta["samples"]==(2048 if group=="training" else 128)
            for key,value in {**meta["range_checks"],"wrapped_torso_mass_kg":meta["torso_mass_kg"]}.items():
                flatten=lambda k:np.asarray(value[k]).flatten()
                for i,(nom,lo,hi,m,sd,p05,p50,p95) in enumerate(zip(*(flatten(k) for k in
                        ("nominal","minimum","maximum","mean","std","q05","q50","q95")),strict=True)):
                    bounds=value.get("configured_bounds",[None,None])
                    records.append(dict(seed=seed,sampling=group,samples=meta["samples"],parameter=key,component=i,
                                        nominal=nom,configured_min=bounds[0],configured_max=bounds[1],minimum=lo,
                                        maximum=hi,mean=m,population_sd=sd,q05=p05,q50=p50,q95=p95))
    write_csv(OUTPUT/"RANDOMIZATION_STATISTICS.csv",records)


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    present=(9001,*FORMAL) if all((BASE/f"seed_{s}"/"eval/100/receipt.json").exists() for s in FORMAL) else (9001,)
    gate=load_json(BASE/"DEVELOPMENT_GATE.json")
    if gate["m3_status"]=="PASS":
        assert len(present)==4, present
    rows=[row for seed in present for row in summarize(seed,BASE)]
    for seed in present:
        run=BASE/f"seed_{seed}"
        for phase in (25,50,75,100):
            receipt=load_json(run/"eval"/str(phase)/"receipt.json")
            runtime=load_json(run/"runtime.json")
            assert receipt["noise"]==runtime["environment"]["noise_config"]
        final=run/"eval/100"
        for f in final.glob("vx_*.png"):
            shutil.copyfile(f,FIG/f"seed{seed}_{f.name}")
    final=final_summaries(rows,present)
    write_csv(OUTPUT/"MOTION_PER_CONDITION.csv",rows)
    write_csv(OUTPUT/"FINAL_PER_SEED.csv",final)
    if len(present)==4:
        samples=defaultdict(list)
        for row in rows:
            if row["seed"] in FORMAL:
                samples[row["percent"],row["vx"],row["yaw"]].append(row)
        write_csv(OUTPUT/"FORMAL_MEAN_STD.csv",across_seed(rows,final,samples))
    use=FORMAL if len(present)==4 else (9001,)
    training_curves(use,rows)
    speed_plot(use,rows)
    distributions(use)
    randomization_table(present)
    formal=[r for r in final if r["formal"] and r["acceptance"]=="PASS"]
    conclusion="PASS" if len(formal)==3 else "PARTIAL_PASS" if formal else "FAIL"
    write_json(OUTPUT/"VALIDATION.json",dict(development=gate["m3_status"],formal_seeds_present=len(present)-1,
               formal_seeds_passed=len(formal),phase_one=conclusion,formal_checkpoints=(len(present)-1)*4,
               formal_evaluation_episodes=(len(present)-1)*1040,development_evaluation_episodes=1040,
               expected_assets=["training logs","native weights","motion episodes","sampled randomization"],
               formal_plan_sha256=digest(Path("stage1/configs/formal_plan.json"))))
    shutil.copyfile(BASE/"DEVELOPMENT_GATE.json",OUTPUT/"DEVELOPMENT_GATE.json")
    if len(present)==4:
        shutil.copyfile(BASE/"FROZEN_FORMAL.json",OUTPUT/"FROZEN_FORMAL.json")


if __name__=="__main__":
    main()

"""Draw the historical timing and frozen-mechanism evidence from CSV and JSON."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go1study.project import ROOT,load_json
from tools.v2_stats import load_csv

F=ROOT/"figures"
SEEDS=(404,606,808)
COLORS=("#2b5d8a","#ba6a36","#3a8571",".45","#6e5491","#9b4452")


def save(fig,name):
    fig.savefig(F/name,dpi=180)
    plt.close(fig)


def history():
    rows=load_csv(ROOT/"results/historical_analysis/windows_25.csv")
    cases=list(dict.fromkeys((r["group"],r["seed"]) for r in rows))
    fig,axes=plt.subplots(2,2,figsize=(12,6.5),layout="constrained")
    for ax,key,title in zip(axes.flat,("tracking","median_episode_steps","median_value_loss","pre_push_failure"),
        ("Completed-episode tracking","Episode duration","Critic loss","Failure before scheduled force")):
        for (g,s),color in zip(cases,COLORS):
            block=[r for r in rows if (r["group"],r["seed"])==(g,s)]
            ax.plot([int(r["end"]) for r in block],[float(r[key]) if r[key] else np.nan for r in block],
                    label=f"{g}/{s}",color=color)
        ax.axvspan(0,42,alpha=.08,color="#999999")
        ax.set(title=title,xlabel="Completed update")
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2)
    save(fig,"01_historical_trajectories.png")


def critic():
    data=[load_csv(ROOT/f"results/recomputed/{s}_first_force_excerpt.csv") for s in SEEDS]
    fig,axes=plt.subplots(3,3,figsize=(13,8.2),layout="constrained")
    for index,(seed,rows) in enumerate(zip(SEEDS,data)):
        onset=next(int(r["control_tick"]) for r in rows if float(r["force_magnitude"])>1e-8)
        ticks=[int(r["control_tick"])-onset for r in rows]
        for j,k in enumerate((119,120,121,122)):
            axes[index,0].plot(ticks,[float(r[f"normalized_{k}"]) for r in rows],label=str(k),color=COLORS[j])
        for j,metric in enumerate(("value","advantage"),1):
            axes[index,j].plot(ticks,[float(r[metric]) for r in rows],label="Factual",color=COLORS[0])
            axes[index,j].plot(ticks,[float(r[metric+"_masked"]) for r in rows],label="Mask 119–122",color=COLORS[1])
        for j,title in enumerate(("Normalized critic features","Value","Unnormalized advantage")):
            ax=axes[index,j]
            ax.axvline(0,ls=":",color="#666666")
            ax.set(title=f"{seed} | {title}",xlabel="Ticks from first nonzero observed force")
            ax.grid(alpha=.18)
    for ax in axes[0]:
        ax.legend(fontsize=7)
    save(fig,"02_paired_first_force_critic.png")


def probabilities():
    fig,ax=plt.subplots(figsize=(10.7,4.8),layout="constrained")
    for i,(s,color) in enumerate(zip(SEEDS,COLORS)):
        val=load_json(ROOT/f"results/recomputed/{s}_probability.json")["before_optimization_current_norm"]["ratio"]
        ax.hlines(i,val["min"],val["max"],color=color,alpha=.6)
        ax.hlines(i,val["p01"],val["p99"],color=color,lw=8)
        ax.scatter(val["median"],i,color="black",s=21,zorder=4)
    ax.axvspan(.8,1.2,color="#b8cddb",alpha=.3,label="PPO clip interval")
    ax.axvline(1,color="#60717a",ls=":")
    ax.set(yticks=range(len(SEEDS)),yticklabels=SEEDS,xlabel="Recomputed probability / stored behavior probability",
           ylabel="Frozen baseline seed",title="Normalization drift before any optimizer step")
    ax.legend()
    save(fig,"03_preoptimization_ratio.png")


def replay():
    variants=("original","lower_lr","resume_adam","adaptive_kl")
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout="constrained",sharey=True)
    for s,ax in zip(SEEDS,axes):
        for label,color in zip(variants,COLORS):
            x=load_json(ROOT/f"results/update_diagnostics/{s}/{label}.json")
            a=x["minibatches_behavior_kl"]
            ax.plot(np.arange(len(a)),a,label=label,color=color,marker=".")
        ax.set(yscale="symlog",title=f"Frozen first batch / {s}",xlabel="Minibatches already applied")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Behavior → current Gaussian KL (nat)")
    axes[-1].legend(fontsize=8)
    save(fig,"04_frozen_update_controls.png")


def controlled():
    rows=load_csv(ROOT/"results/summaries/controls.csv")
    rows=[r for r in rows if not r["group"].startswith(("L0_", "L1_"))]
    cases=list(dict.fromkeys((r["group"],r["seed"]) for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),layout="constrained")
    for (g,s),color in zip(cases,COLORS*3):
        z=sorted((r for r in rows if (r["group"],r["seed"])==(g,s)),key=lambda r:int(r["update"]))
        for j,key in enumerate(("normal_success","recovery_auc")):
            axes[j].plot([int(r["update"]) for r in z],[float(r[key]) for r in z],color=color,marker="o",
                         label=f"{g}/{s}",ls="--" if s!="404" else "-")
    for ax,title in zip(axes,("No-push task success","Recovery AUC")):
        ax.set(title=title,xlabel="Completed PPO updates",ylim=(0,1.04))
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=7,ncol=2)
    save(fig,"05_live_controlled_rollouts.png")


def historical_branches():
    rows=load_csv(ROOT/"results/summaries/controls.csv")
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained",sharex=True,sharey=True)
    for row, (seed, start, group) in enumerate(((404,901,"B0"),(606,401,"B2"))):
        for treatment, name, color in (("L0","Original LR",COLORS[0]),("L1","Lower LR",COLORS[1])):
            matches=sorted((item for item in rows if item["group"]==f"{treatment}_{seed}"),
                           key=lambda item:int(item["update"]))
            updates=[int(item["update"]) for item in matches]
            for col,(field,title) in enumerate((("normal_success","No-push task success"),
                                               ("recovery_auc","Recovery AUC"))):
                axes[row,col].plot(updates,[float(item[field]) for item in matches],
                                   color=color, marker="o",label=name)
                axes[row,col].set(title=f"{group}/{seed}, historical start {start} | {title}",
                                  xlabel="New updates after checkpoint",ylim=(0,1.025))
                axes[row,col].grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    save(fig,"06_historical_checkpoint_branches.png")


def main():
    F.mkdir(parents=True,exist_ok=True)
    history()
    critic()
    probabilities()
    replay()
    controlled()
    historical_branches()


if __name__=="__main__":
    main()

"""Plot comparisons and seed points from actual TensorBoard and episode outputs."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from go1study.project import ROOT,config


COLORS={"B0":"#4d6d9a","B1":"#4f9b91","B2":"#d27035","B3":"#875e9b"}


def events(path):
    data=EventAccumulator(str(path),size_guidance={"scalars":0}).Reload()
    return {tag:data.Scalars(tag) for tag in data.Tags()["scalars"]}


def choose(data,suffix):
    matches=[tag for tag in data if tag==suffix or tag.endswith("/"+suffix)]
    if not matches:
        raise RuntimeError(f"Missing required TensorBoard tag {suffix}; available {sorted(data)}")
    return min(matches,key=len)


def draw_series(ax,vals,label,color):
    common=sorted(set.intersection(*(set(item) for item in vals)))
    values=np.array([[series[i] for i in common] for series in vals])
    if not common:
        raise RuntimeError(f"No common iterations for {label}")
    center=values.mean(0)
    spread=values.std(0,ddof=1) if len(vals)>1 else np.zeros_like(center)
    ax.plot(common,center, color=color,label=label,lw=1.5)
    ax.fill_between(common,center-spread,center+spread,color=color,alpha=.17)


def commit_figure(figure, name):
    figure.savefig(ROOT/"figures"/name,dpi=110)
    plt.close(figure)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    settings=config()
    groups=list(settings["groups"])
    seeds=[9001] if args.smoke else settings["training"]["seeds"]
    table={}
    target=ROOT/"logs/csv"
    target.mkdir(exist_ok=True)
    for group in groups:
        for seed in seeds:
            path=ROOT/"logs"/("smoke" if args.smoke else "train")/group/str(seed)
            data=events(path)
            table[group,seed]={tag:{e.step+1:e.value for e in samples} for tag,samples in data.items()}
            with (target/f"{group}_{seed}.csv").open("w",newline="") as stream:
                out=csv.writer(stream)
                out.writerow(["group","seed","iteration","tag","value","wall_seconds_unix"])
                for tag,samples in data.items():
                    out.writerows((group,seed,e.step+1,tag,e.value,e.wall_time) for e in samples)
    fig,axes=plt.subplots(2,1,figsize=(12.8,8.5),layout="constrained",sharex=True)
    for group in groups:
        block=[table[group,s] for s in seeds]
        for ax,tag in zip(axes,("Train/mean_reward","reward/tracking_lin_vel")):
            data=[d[choose(d,tag)] for d in block]
            draw_series(ax,data,group,COLORS[group])
    for ax,title in zip(axes,("Mean episode reward","Linear velocity tracking reward")):
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
        ax.legend()
    axes[-1].set_xlabel("PPO update")
    commit_figure(fig,"smoke_train_reward_curve.png" if args.smoke else "train_reward_curve.png")
    if args.smoke:
        return
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.7),layout="constrained",sharex=True,sharey=True)
    for group,ax in zip(groups,axes.flatten()):
        receipts=[]
        for seed in seeds:
            path=ROOT/"logs/train"/group/str(seed)/"course_updates.jsonl"
            receipts.append([json.loads(line) for line in path.read_text().splitlines()])
        slots=range(3) if group in ("B2","B3") else [0]
        for slot in slots:
            vals=[{r["iteration"]:r["caps"][slot] for r in block} for block in receipts]
            draw_series(ax,vals,["Low","Medium","High"][slot] if len(slots)==3 else "Common cap",
                        ["#3c78b5","#d27035","#4f9b91"][slot])
        ax.set_title(group)
        ax.set_ylabel("Amplitude cap a")
        ax.set_xlabel("PPO update")
        ax.set_ylim(0,3.1)
        ax.grid(alpha=.2)
        ax.legend()
    commit_figure(fig,"curriculum_cap_curve.png")

    with (ROOT/"results/per_seed.csv").open() as handle:
        per={(r["group"],int(r["seed"]),r["scene"],r["metric"]):float(r["value"]) for r in csv.DictReader(handle)}
    markers=("o","s","^")
    panels=[("S1","fixed_horizon_rmse","Fixed-horizon velocity RMSE (m/s)"),
            ("S2","success","Push recovery (%)"),("S3","success","Rough-terrain success (%)"),
            ("S4","success","OOD success (%)")]
    def compare(panels,exp,title,filename):
        fig,axes=plt.subplots(2,2,figsize=(12.8,7.8),layout="constrained")
        fig.suptitle(title)
        for ax,(scene,metric,label) in zip(axes.flatten(),panels):
            scale=100 if metric in ("success","failed") else 1
            for i,group in enumerate(exp):
                values=[scale*per[group,s,scene,metric] for s in seeds]
                ax.errorbar(i,np.mean(values),yerr=np.std(values,ddof=1),fmt="_",ms=18,capsize=5,lw=1.8,color=COLORS[group])
                for k,(value,marker) in enumerate(zip(values,markers)):
                    ax.scatter(i+(k-1)*.08,value,color=COLORS[group],marker=marker,facecolors="none",zorder=4,
                               label=str(seeds[k]) if i==0 else None)
            ax.set_xticks(range(len(exp)), exp)
            ax.set_title(scene+" · "+label)
            ax.grid(axis="y",alpha=.2)
        axes.flatten()[0].legend(title="Training seed")
        commit_figure(fig,filename)
    compare(panels,groups,"Evaluation using final checkpoints","main_results_scenarios.png")
    compare([panels[1],panels[0],("S2","mean_action_delta","Action changes per step"),("S2","failed","Fall rate (%)")],
            ["B1","B2","B3"],"Speed conditioning and the action-rate penalty","ablation_B1_B3.png")


if __name__=="__main__":
    main()


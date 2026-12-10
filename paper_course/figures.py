"""Generate published plots from the fixed assay ledgers and original rollout renders."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from paper_course.evaluate import ROOT
from paper_course.metrics import DATA, REPORT, SEEDS, METHODS, tab

FIG=ROOT/"figures"
PALETTE=dict(BASE="#646d79",A="#996140",B="#2777a1",G="#278464",**{"G-R":"#943b79"})


def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/name,dpi=120,facecolor="white")
    plt.close(fig)


def marks(ax,title):
    ax.set_title(title,pad=10,fontsize=11)
    ax.grid(axis="y",alpha=.2)


def heatmaps(filename,modes,rows):
    fig,axes=plt.subplots(3,len(modes),figsize=(max(12,len(modes)*3.),8),layout="constrained",squeeze=False)
    legend_names=(("rmse_v","vx RMSE (m/s)"),("rmse_yaw","yaw RMSE (rad/s)"),("success","Joint success share"))
    for j,method in enumerate(modes):
        subset=[r for r in rows if r["method"]==method and r["phase"]=="100"]
        n=max(int(r["i"]) for r in subset)+1
        for i,(metric,label) in enumerate(legend_names):
            a=np.zeros((n,n))
            for x in range(n):
                for y in range(n):
                    a[y,x]=st.mean(float(r[metric]) for r in subset if int(r["i"])==x and int(r["j"])==y)
            ax=axes[i,j]
            im=ax.imshow(a,origin="lower",extent=(-3,3,-3,3),cmap="viridis" if metric=="success" else "magma",
                         vmin=0,vmax=1. if metric=="success" else 5.5,aspect="auto")
            ax.set_title(f"{method} / {label}")
            if i==2:
                ax.set_xlabel("Commanded body vx (m/s)")
            if j==0:
                ax.set_ylabel("Yaw command (rad/s)")
        if j==len(modes)-1:
            for i,(_,label) in enumerate(legend_names):
                fig.colorbar(axes[i,j].images[0],ax=axes[i],fraction=.023,pad=.01)
    save(fig,filename)


def support_map(rows,name,title,labels):
    fig,axes=plt.subplots(1,len(labels),figsize=(max(12,len(labels)*3),6.2),layout="constrained",squeeze=False)
    for ax,label in zip(axes.flat,labels,strict=True):
        subset=[r for r in rows if r["phase"]=="100" and (r["method"]==label or r["seed"]==label)]
        field=np.zeros((12,12))
        for x in range(12):
            for y in range(12):
                field[y,x]=st.mean(r["active"]=="True" for r in subset if (int(r["i"]),int(r["j"]))==(x,y))
        im=ax.imshow(field,origin="lower",extent=(-3,3,-3,3),vmin=0,vmax=1,cmap="viridis",aspect="equal")
        ax.set(title=label,xlabel="Commanded vx (m/s)",ylabel="Yaw (rad/s)")
    fig.colorbar(im,ax=axes,fraction=.022,pad=.015,label="Fraction of seeds reaching the cell criterion")
    fig.suptitle(title)
    save(fig,name)


def diagram():
    fig,ax=plt.subplots(figsize=(12,6.2),layout="constrained")
    ax.set(xlim=(0,12),ylim=(0,6),title="Go1 Brax PPO with one shared command curriculum")
    ax.axis("off")
    boxes=[(0.45,3.9,"Native physics\n8192 environments"),(4.6,3.9,"PPO collector\n20 controls, four devices"),
           (8.8,3.9,"Raw tracking components\nscore the command just executed"),
           (8.8,1.35,"Global feedback\ninteger counts, all devices"),
           (4.6,1.35,"Shared command weights\nBox marginals or joint Grid"),
           (0.45,1.35,"Native command timer\nnew cell + continuous jitter")]
    for x,y,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),2.7,1.,boxstyle="round,pad=.17",facecolor="#e5f1ec",
                                    edgecolor="#2b6553",lw=1.2))
        ax.text(x+1.35,y+.50,label,ha="center",va="center",fontsize=11)
    for a,b in [((3.3,4.4),(4.4,4.4)),((7.45,4.4),(8.65,4.4)),((10.15,3.7),(10.15,2.5)),
                ((8.65,1.85),(7.45,1.85)),((4.45,1.85),(3.3,1.85)),((1.8,2.55),(1.8,3.7))]:
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",color="#516579",lw=1.8))
    ax.text(6,.55,"Official PPO updates, physical randomization and observation noise remain enabled.",ha="center",fontsize=10)
    save(fig,"01_framework.png")

    fig,axes=plt.subplots(1,2,figsize=(12,6.1),layout="constrained")
    x=np.arange(-2.75,3,.5)
    left=np.outer(np.maximum(0,1-np.abs(x)/3),np.maximum(0,1-np.abs(x)/3))
    right=left*np.where((np.abs(x[:,None])>1.25)&(np.abs(x[None,:])>1.25),.12,1.)
    for ax,u,title in zip(axes,(left,right),("Box: independent marginals","Grid: joint task weights"),strict=True):
        ax.imshow(u,origin="lower",extent=(-3,3,-3,3),vmin=0,vmax=1,cmap="viridis",aspect="equal")
        ax.set(title=title,xlabel="Body vx (m/s)",ylabel="Yaw (rad/s)")
    fig.suptitle("Illustration of the distributions, not sampled experimental results")
    save(fig,"02_box_vs_grid.png")


def curves(stats):
    fig,axes=plt.subplots(1,2,figsize=(12,6.1),layout="constrained")
    for m in METHODS[1:]:
        samples=[]
        for seed in SEEDS:
            p=DATA/"formal"/f"{m}_{seed}"/"course.jsonl"
            record=sorted([json.loads(l) for l in p.read_text().splitlines()],key=lambda x:x["step"])
            x=np.array([0,*[r["step"] for r in record]])
            reward=np.array([0.,*[r["reward_sum"] for r in record]])
            y=np.diff(reward)/np.diff(x)
            samples.append((x[1:]/1e6,y))
        xb=samples[0][0]
        ys=np.stack([a[1] for a in samples])
        axes[0].plot(xb,ys.mean(0),"o-",color=PALETTE[m],label=m)
        axes[0].fill_between(xb,ys.mean(0)-ys.std(0,ddof=1),ys.mean(0)+ys.std(0,ddof=1),
                             alpha=.14,color=PALETTE[m])
        sub=sorted([r for r in stats if r["method"]==m and r["scenario"]=="expanded" and r["metric"]=="success"],key=lambda r:int(r["phase"]))
        x=np.array([int(r["phase"]) for r in sub])
        y=np.array([float(r["mean"]) for r in sub])
        err=np.array([float(r["sample_sd"]) for r in sub])
        axes[1].errorbar(x,y,yerr=err,fmt="o-",capsize=3,color=PALETTE[m],label=m)
    axes[0].set(xlabel="Environment steps (millions)",ylabel="Actual PPO reward per control")
    marks(axes[0],"Training reward (interval means)")
    axes[1].set(xlabel="Checkpoint (% nominal budget)",ylabel="Joint tracking success",
                xticks=[25,50,75,100],ylim=(-.05,1.06))
    marks(axes[1],"Frozen flat-task learning curve")
    for ax in axes: ax.legend()
    save(fig,"03_training_and_learning.png")


def weight_panels(rows):
    fig,axes=plt.subplots(2,4,figsize=(13.5,7),layout="constrained")
    for i,method in enumerate(("B","G")):
        for j,phase in enumerate((25,50,75,100)):
            subset=[r for r in rows if r["method"]==method and r["phase"]==str(phase)]
            a=np.array([st.mean(float(r["weight"]) for r in subset if int(r["i"])==x and int(r["j"])==y)
                        for y in range(12) for x in range(12)]).reshape(12,12)
            ax=axes[i,j]
            ax.imshow(a,origin="lower",extent=(-3,3,-3,3),vmin=0,vmax=1,cmap="viridis")
            ax.set(title=f"{method} {phase}%",xlabel="vx (m/s)",ylabel="Yaw (rad/s)")
    fig.colorbar(axes[1,-1].images[0],ax=axes,shrink=.78,label="Weight (Box: product of axis weights)")
    save(fig,"04_course_weights.png")


def area(rows):
    fig,ax=plt.subplots(figsize=(12,6.2),layout="constrained")
    for method in METHODS:
        sub=[r for r in rows if r["method"]==method and r["phase"]=="100"]
        x=sorted({float(r["threshold"]) for r in sub})
        vals=[[float(r["area"]) for r in sub if float(r["threshold"])==t] for t in x]
        y=np.asarray([st.mean(v) for v in vals])
        sd=np.asarray([st.stdev(v) for v in vals])
        ax.plot(x,y,"o-",label=method,color=PALETTE[method])
        ax.fill_between(x,np.maximum(y-sd,0.),np.minimum(y+sd,36.),color=PALETTE[method],alpha=.12)
    ax.set(xlabel="Numerical sum of vx and yaw RMSE thresholds",ylabel="Command area (m·rad/s²)",
           title="Effective command area across tracking-error thresholds",ylim=(-1,37))
    ax.legend()
    ax.grid(alpha=.24)
    save(fig,"06_area_thresholds.png")


def bars(stats,name,items,title):
    fig,axes=plt.subplots(1,len(items),figsize=(max(12,4*len(items)),6.2),layout="constrained",squeeze=False)
    for ax,(scene,met,label) in zip(axes.flat,items,strict=True):
        for i,m in enumerate(METHODS):
            match=[r for r in stats if (r["phase"],r["method"],r["scenario"],r["metric"])==("100",m,scene,met)]
            if not match or not match[0]["mean"]:
                continue
            r=match[0]
            ax.bar(i,float(r["mean"]),color=PALETTE[m],yerr=float(r["sample_sd"]),alpha=.7,capsize=4)
            ax.scatter([i-.14,i,i+.14],[float(r[f"seed{s}"]) for s in SEEDS],color="#20242b",s=12,zorder=3)
        ax.set(xticks=list(range(len(METHODS))),xticklabels=METHODS,ylabel=label)
        marks(ax,title if len(items)==1 else scene+" / "+met)
    fig.suptitle(title)
    save(fig,name)


def film():
    import cv2
    for sc,number in (("fundamental",10),("slope",11)):
        source=DATA/"assays"/"G_101_p100"/f"{sc}.mp4"
        if not source.is_file():
            source=DATA/"reference_extras_101"/f"{sc}.mp4"
        stream=cv2.VideoCapture(str(source))
        count=int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        assert count>0,source
        tiles=[]
        records=[]
        for i,fraction in enumerate((.14,.36,.58,.8),1):
            frame=int((count-1)*fraction)
            stream.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,bgr=stream.read()
            assert ok
            file=f"{number:02d}_{sc}_frame{i:02d}.png"
            image=cv2.resize(bgr,(1280,720),interpolation=cv2.INTER_CUBIC)
            assert cv2.imwrite(str(FIG/file),image)
            tiles.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            records.append(dict(image=file,video=source.as_posix(),frame=frame,control_tick=frame*2))
        stream.release()
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for i,(ax,im,r) in enumerate(zip(axes.flat,tiles,records,strict=True)):
            ax.imshow(im)
            ax.axis("off")
            ax.set_title(f"{(r['control_tick']*.02):.2f} s")
        fig.suptitle(f"Representative actual rollout · {sc}")
        save(fig,f"{number:02d}_{sc}_keyframes.png")
        with (REPORT/f"FIGURE_FRAMES_{sc}.json").open("w") as fd:
            json.dump(records,fd,indent=2)


def main(only_boundary):
    boundary=tab(REPORT/"BOUNDARY_CELLS.csv")
    heatmaps("BOUNDARY_HEATMAP.png",["BASE"],boundary)
    support_map(boundary,"BOUNDARY_EFFECTIVE_REGION.png","Prior baseline control coverage by training seed",["101","202","303"])
    if only_boundary:
        return
    diagram()
    stats=tab(REPORT/"GROUP_STATS.csv")
    curves(stats)
    weight_panels(tab(REPORT/"ACTUAL_EXPOSURE.csv"))
    cells=tab(REPORT/"COMMAND_CELLS.csv")
    heatmaps("05_final_heatmaps.png",METHODS,cells)
    support_map(cells,"12_effective_regions.png","Reproducibility of effective command coverage",METHODS)
    area(tab(REPORT/"AREA_THRESHOLDS.csv"))
    bars(stats,"07_policy_comparison.png",[("expanded","success","Joint success"),("expanded","area","Area (m·rad/s²)"),
          ("fundamental","success","Joint success")],"Common nominal physical evaluation")
    bars(stats,"08_robustness.png",[("slope","success","Joint success"),("push","recovered","Recovery"),
          ("noise0","success","Joint success"),("noise2","success","Joint success")],"Multi-scenario behavior")
    bars(stats,"09_ablation.png",[("expanded","action_step","Mean action change per active control"),
          ("expanded","roll","RMS roll (deg)"),("expanded","rmse_v","vx RMSE (m/s)")],"Action-rate reward ablation and controls")
    film()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--boundary-only",action="store_true")
    main(p.parse_args().boundary_only)

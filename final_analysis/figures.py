"""Render the final Go1 analysis figures from audited tables and actual rollouts."""
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_analysis.audit import METHODS, SEEDS, OUT, STAT, table, read

FIG=OUT/"figures"
COL={"BASE":"#5E6577","A":"#B38165","B":"#2069A6","G":"#1E795D","G-R":"#7D5FA0"}
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":10,
                     "axes.titlesize":11,"font.size":10,"figure.dpi":135,"savefig.dpi":135})

def render(fig,name):
    fig.savefig(FIG/name,facecolor="white")
    plt.close(fig)

def group_values():
    return {(r["method"],r["scenario"],r["phase"],r["metric"]):r for r in table(STAT/"GROUP_STATS.csv")}

def outcomes(stats):
    fig,ax=plt.subplots(figsize=(10,5.6),layout="constrained")
    pieces=(("success","Tracked and finished","#216F5C"),("tracking_failure","Finished, missed target","#D5A448"),
            ("fall","Fall","#984D4D"),("numerical","Numerical stop","#758191"))
    top=np.zeros(5)
    for k,title,col in pieces:
        segment=np.asarray([float(stats[m,"expanded","100",k]["mean"])*100 for m in METHODS])
        ax.bar(METHODS,segment,bottom=top,color=col,label=title,width=.62)
        for i,x in enumerate(segment):
            if x>=7:
                ax.text(i,top[i]+x/2,f"{x:.1f}%",color="#1C232A" if k=="tracking_failure" else "white",ha="center",va="center")
        top+=segment
    ax.set(ylim=(0,104),ylabel="Share of evaluated episodes (%)",
           title="What actually happened across the expanded command grid")
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.08),frameon=False)
    render(fig,"F01_outcomes.png")

def speed_lines():
    rows=table(STAT/"STRATA_GROUP.csv")
    fig,axs=plt.subplots(2,2,sharex=True,figsize=(13.0,7.1),layout="constrained")
    for ax,(k,label) in zip(axs.flat,(("success","Joint success (%)"),("fall","Fall (%)"),
                                     ("rmse_v","Body-x speed RMSE (m/s)"),("rmse_yaw","Yaw RMSE (rad/s)")),strict=True):
        factor=100 if k in ("success","fall") else 1
        for m in METHODS:
            series=sorted([r for r in rows if (r["method"],r["phase"],r["stratum"],r["metric"])==(m,"100","vx",k)],key=lambda r:float(r["level"]))
            for seed in SEEDS:
                ax.plot([float(r["level"]) for r in series],[factor*float(r[f"seed{seed}"]) for r in series],color=COL[m],lw=.55,alpha=.25)
            ax.plot([float(r["level"]) for r in series],[factor*float(r["mean"]) for r in series],color=COL[m],label=m,marker="o",ms=3)
        ax.set(title=label)
        ax.axvline(0,color="0.7",lw=1)
        ax.grid(axis="y",alpha=.25)
    for ax in axs[-1]:
        ax.set_xlabel("Commanded vx (m/s) · backward ← 0 → forward")
    axs[0,0].legend(ncol=3,frameon=False,fontsize=8)
    fig.suptitle("Direction matters · thin lines show individual training seeds")
    render(fig,"F02_signed_speed.png")

def maps():
    rows=table(STAT/"MATCHED_CELLS.csv")
    values=(("delta_success","Success (percentage points)",100),("delta_fall","Falls (percentage points)",100),
            ("delta_v_rmse","Body-x RMSE (m/s)",1),("delta_yaw_rmse","Yaw RMSE (rad/s)",1))
    fig,axes=plt.subplots(2,4,figsize=(13.5,7.4),layout="constrained")
    for j,(metric,label,factor) in enumerate(values):
        limit=max(abs(float(r[metric])*factor) for r in rows if r["method"] in ("B","G"))
        for i,m in enumerate(("B","G")):
            by={(float(r["vx"]),float(r["yaw"])):float(r[metric])*factor for r in rows if r["method"]==m}
            xs=sorted({v[0] for v in by}); ys=sorted({v[1] for v in by})
            matrix=[[by[x,y] for x in xs] for y in ys]
            ax=axes[i,j]
            cmap="RdBu" if metric=="delta_success" else "RdBu_r"
            im=ax.imshow(matrix,origin="lower",extent=(-3,3,-3,3),vmin=-limit,vmax=limit,cmap=cmap)
            ax.set(title=f"{m} − BASE\n{label}",xlabel="Target vx (m/s)",ylabel="Target yaw (rad/s)")
            fig.colorbar(im,ax=ax,shrink=.65)
    fig.suptitle("Matched initializations · blue denotes improved performance")
    render(fig,"F03_matched_grid_delta.png")

def diagnostic():
    fixed=read(OUT/"protocol.json")["diagnostic"]["representative"]
    record=table(STAT/"DIAGNOSTIC_BY_EPISODE.csv")
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.1),layout="constrained")
    for i,direction in enumerate(("forward","backward")):
        vx,yaw=fixed[direction]
        for m in ("BASE","B","G"):
            r,=[r for r in record if (r["method"],int(r["seed"]),float(r["vx"]),float(r["yaw"]),int(r["initialization"]))==(m,fixed["train_seed"],vx,yaw,604001)]
            j=int(r["diagnostic_row"]); steps=int(r["valid_steps"])
            with np.load(r["source"]) as a:
                tick=.02*(np.arange(steps)+1)
                packet=a["packet"][:steps,j]; action=a["action"][:steps,j]
                for c,y in enumerate((packet[:,0], np.linalg.norm(action,axis=1)/np.sqrt(action.shape[1]),np.cumsum(packet[:,0])*.02)):
                    axes[i,c].plot(tick,y,c=COL[m],lw=.95,label=f"{m} ({r['diagnostic_stop'].lower()})")
        labels=("Measured body vx (m/s)","RMS of 12 normalized commands","Signed body-x travel (m)")
        axes[i,0].axhline(vx,color="black",ls="--",lw=.7,label="Target")
        for c,ax in enumerate(axes[i]):
            ax.set(ylabel=labels[c],xlabel="Time since reset (s)",title=f"{direction.title()} {vx:+.2f} m/s · yaw {yaw:+.2f} rad/s",xlim=(0,20.2))
            ax.grid(alpha=.2)
        axes[i,0].legend(frameon=False,fontsize=8,loc="best")
    fig.suptitle("Fixed matched episodes · training seed 101, initialization 604001")
    render(fig,"F04_diagnostic_traces.png")
    index=read(OUT/"raw/frames/INDEX.json")
    f,axs=plt.subplots(3,4,figsize=(13,7.4),layout="constrained")
    for i,m in enumerate(("BASE","B","G")):
        items=[r for r in index if (r["direction"],r["method"])==("forward",m)]
        for j,r in enumerate(items):
            ax=axs[i,j]; bgr=cv2.imread(r["file"])
            assert bgr is not None
            ax.imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            ax.set_title(f"{m} · {r['time_s']:.2f} s · {r['stop']}")
            ax.axis("off")
    f.suptitle("Go1 at +2.75 m/s target · actual matched forward rollout")
    render(f,"F05_diagnostic_keyframes.png")

def learning(stats):
    rows=table(STAT/"STRATA_GROUP.csv")
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.4),layout="constrained")
    for ax,(scene,k,name) in zip(axes.flat,(("expanded","success","Joint success (%)"),("expanded","area","Effective area (m·rad/s²)"),
        ("expanded","survival","Survival (%)"),("forward","success","Forward success (%)"),
        ("backward","success","Backward success (%)"),("learning_auc","success","Normalized success AUC (%)")),strict=True):
        for i,m in enumerate(METHODS[1:]):
            factor=1 if k=="area" else 100
            if scene=="learning_auc":
                record=stats[m,scene,"100",k]
                obs=[float(record[f"seed{s}"])*factor for s in SEEDS]
                ax.bar(i,mean(obs),yerr=stdev(obs),color=COL[m],alpha=.75,capsize=4)
                ax.scatter([i-.12,i,i+.12],obs,color="#172630",s=12)
                ax.set_xticks(range(4),METHODS[1:])
            else:
                phases=("25","50","75","100")
                if scene=="expanded":
                    items=[stats[m,scene,p,k] for p in phases]
                else:
                    items=[next(r for r in rows if (r["method"],r["stratum"],r["level"],r["phase"],r["metric"])==(m,"direction",scene,p,k)) for p in phases]
                vals=[float(r["mean"])*factor for r in items]
                sd=[float(r["sample_sd"])*factor for r in items]
                ax.errorbar([int(p) for p in phases],vals,yerr=sd,marker="o",capsize=3,label=m,color=COL[m])
                ax.set_xticks([25,50,75,100])
                ax.set_xlabel("Training budget (%)")
        ax.set_title(name); ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False,ncol=2)
    fig.suptitle("Learning progress across three training seeds")
    render(fig,"F06_learning_profile.png")

def exposure():
    rows=table(STAT/"EXPOSURE_REGIONS.csv")
    fig,axes=plt.subplots(2,2,figsize=(12.5,7.25),layout="constrained")
    specs=(("outside_initial","fraction","Outside the initial box (%)"),("all","positive_cells","Positive-weight cells"),
           ("fast_forward","fraction","Fast forward commands (%)"),("fast_backward","fraction","Fast backward commands (%)"))
    for ax,(region,k,label) in zip(axes.flat,specs,strict=True):
        for m in METHODS[1:]:
            seq=defaultdict(list)
            for r in rows:
                if (r["method"],r["region"])==(m,region):
                    seq[int(r["step"])].append(float(r[k])*(100 if k=="fraction" else 1))
            xx=np.asarray(list(sorted(seq)))/1e6
            y=np.asarray([mean(seq[k]) for k in sorted(seq)])
            minimum=[min(seq[k]) for k in sorted(seq)]; maximum=[max(seq[k]) for k in sorted(seq)]
            ax.plot(xx,y,color=COL[m],label=m,marker=".",lw=1.1)
            ax.fill_between(xx,minimum,maximum,color=COL[m],alpha=.11)
        ax.set(title=label,xlabel="Global environment steps (millions)")
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False)
    fig.suptitle("Curriculum opening and actual control-step exposure")
    render(fig,"F07_exposure.png")

def robustness(stats):
    fig,axes=plt.subplots(2,3,figsize=(13,7.2),layout="constrained")
    for ax,(scene,met,label) in zip(axes.flat,
      (("slope","rmse_v","Slope · vx RMSE (m/s)"),("push","post_push_rmse_v","After push · vx RMSE (m/s)"),
       ("push","post_push_rmse_yaw","After push · yaw RMSE (rad/s)"),("push_control","roll","No push · roll RMSE (deg)"),
       ("noise2","rmse_v","2× noise · vx RMSE (m/s)"),("noise2","action_step","2× noise · action change per step")),strict=True):
        for i,m in enumerate(METHODS):
            r=stats[m,scene,"100",met]
            obs=[float(r[f"seed{s}"]) for s in SEEDS]
            ax.bar(i,mean(obs),yerr=stdev(obs),color=COL[m],alpha=.75,capsize=3)
            ax.scatter([i-.13,i,i+.13],obs,color="#1F2127",s=10)
        ax.set(xticks=range(len(METHODS)),xticklabels=METHODS,title=label)
        ax.grid(axis="y",alpha=.22)
    fig.suptitle("Secondary metrics reveal differences below the success ceiling")
    render(fig,"F08_robustness_errors.png")

if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    stats=group_values()
    outcomes(stats)
    speed_lines()
    maps()
    diagnostic()
    learning(stats)
    exposure()
    robustness(stats)

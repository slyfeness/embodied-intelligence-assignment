"""Plot only measured V7 evidence and preserve plotting inputs in the report index."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go1study.project import ROOT
from tools.v7_capability import read_rows
from tools.v7_aggregate import ARMS, avg, groups


COLORS={"BASE":"#657083","C0":"#64748b","B0":"#79aeba","B1":"#0e7490","D0":"#d97706","D1":"#7c3aed",
        "D2":"#14532d","A1":"#397147","A2":"#a33e61","B1-P":"#3730a3"}


def save(fig, folder, title):
    fig.tight_layout()
    fig.savefig(folder/title,dpi=150)
    plt.close(fig)


def historical(results,out):
    data=read_rows(results/"summary/historical_capability.csv")
    fig, axes=plt.subplots(1,3,figsize=(12.6,5),sharey=True)
    for axis,frames in zip(axes,("0","1","2"),strict=True):
        subset=[x for x in data if x["band"]==frames]
        for n,field in enumerate(("ordinary_no_push","strict_no_push","strong_auc")):
            axis.bar(np.arange(len(subset))+(n-1)*.23,[float(r[field]) for r in subset],width=.22,
                     label=("Ordinary no push","Strict no push","Strong push AUC")[n])
        axis.set(title=f"{(.4,.8,1.2)[int(frames)]:.1f} m/s",xticks=list(range(len(subset))),
                 xticklabels=[r["group"] for r in subset],ylim=(0,1.06))
        axis.tick_params(axis="x",labelrotation=40)
    axes[0].set_ylabel("Mean over training seeds")
    axes[-1].legend(loc="lower left",fontsize=8)
    save(fig,out,"01_capability_decomposition.png")
    pairs=read_rows(results/"capability_audit/paired_motion_push_outcomes.csv")
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.85),sharex=True,sharey=True)
    for axis,a in zip(axes,(3.,4.5,6.),strict=True):
        select=[r for r in pairs if r["speed_bin"]=="2" and r["group"]=="BASE" and float(r["amplitude"])==a]
        total=sum(int(r["n"]) for r in select)
        cell=lambda k:sum(int(r[k]) for r in select)
        matrix=np.array([[cell("both_fail"),cell("reverse")],[cell("loss"),cell("both_pass")]])
        axis.imshow(matrix/total,vmin=0,vmax=.6,cmap="Blues")
        for i,j in np.ndindex(2,2):
            axis.text(j,i,f"{matrix[i,j]}/{total}",ha="center",va="center",
                      color="white" if matrix[i,j]/total>.38 else "black")
        axis.set(title=f"a = {a:g}, 1.2 m/s",xticks=[0,1],yticks=[0,1],xlabel="Push outcome",
                 xticklabels=["Fail","Pass"],yticklabels=["Fail","Pass"])
    axes[0].set_ylabel("Strict no-push outcome")
    save(fig,out,"02_paired_matrix.png")
    fig,ax=plt.subplots(1,2,figsize=(11.5,5),sharey=True)
    for g in ("BASE","B1","D0","D1","D2"):
        for axis,field in zip(ax,("net_extra_loss","positive_loss"),strict=True):
            subset=[r for r in pairs if r["group"]==g and r["speed_bin"]=="2"]
            dose=sorted({float(r["amplitude"]) for r in subset})
            axis.plot(dose,[avg(float(r[field]) for r in subset if float(r["amplitude"])==a) for a in dose],
                      "o-",color=COLORS[g],label=g)
    for axis,title in zip(ax,("Net loss (positive minus reverse)","Positive loss only"),strict=True):
        axis.axhline(0,color=".5",lw=.8)
        axis.set(title=title,xlabel="Amplitude a")
    ax[0].set_ylabel("Fraction of all paired high-speed episodes")
    ax[-1].legend()
    save(fig,out,"04_incremental_push_loss.png")


def plot_trace(results,out):
    path=results/"paired_replay/11011/control_steps.npz"
    with np.load(path) as packet:
        arrays=packet["packet"]
    episodes=read_rows(path.with_name("episodes.csv"))
    choices=[(i,r) for i,r in enumerate(episodes) if r["pair_id"]==episodes[0]["pair_id"] and
             float(r["push_amplitude_a"]) in (0.,3.,6.)]
    fig, axes=plt.subplots(3,1,figsize=(10.6,7.5),sharex=True)
    for (i,r),color in zip(choices,("#64748b","#0e7490","#b45309"),strict=True):
        # Training-independent, locked first pair. Plot 3.8–7.4 s at 50 Hz.
        t=np.arange(len(arrays))*.02
        axes[0].plot(t,arrays[:,i,3],color=color,label=f"a = {float(r['push_amplitude_a']):g}")
        angles=np.rad2deg(arrays[:,i,5:7])
        axes[1].plot(t,np.max(np.abs(angles),axis=1),color=color)
        axes[2].plot(t,np.linalg.norm(arrays[:,i,9:12],axis=1),color=color)
    axes[0].axhline(1.2,color="k",ls=":")
    axes[0].axhspan(1.0,1.4,color=".8",alpha=.3)
    axes[1].axhline(15,color="k",ls=":")
    axes[0].legend(ncol=3)
    axes[0].set_ylabel("Forward speed [m/s]")
    axes[1].set_ylabel("Max |roll/pitch| [°]")
    axes[2].set(ylabel="Force [N]",xlabel="Control time [s]",xlim=(3.8,7.4))
    save(fig,out,"03_high_speed_traces.png")


def learnability(results,out):
    rows=read_rows(results/"learnability_analysis/learnability_vs_future_progress.csv")
    data=[r for r in rows if r["arm"]=="D0" and r["split"]=="7301:0"]
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharex=True,sharey=True)
    for b,axis in enumerate(axes):
        group=[r for r in data if int(r["band"])==b]
        for (seed,),points in sorted(groups(group,("seed",)).items()):
            axis.scatter([float(r["L"]) for r in points],[float(r["G"]) for r in points],s=11,alpha=.55,label=seed)
        axis.axhline(0,color=".6",lw=.6)
        axis.set(xlabel="Score L, first independent subset",title=f"Speed bin {b+1}")
    axes[0].set_ylabel("Next p minus current p, disjoint second subset")
    axes[-1].legend(fontsize=7)
    save(fig,out,"05_learnability_future_progress.png")
    rows=read_rows(results/"learnability_analysis/sampling_saturation_analysis.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.5,5))
    for lam,color in ((0.,"#b45309"),(.01,"#0e7490"),(.05,"#397147")):
        data=[r for r in rows if float(r["lambda_"])==lam]
        axes[0].scatter([float(r["score_total"]) for r in data],[float(r["flip_tv_max"]) for r in data],
                        s=10,alpha=.55,color=color,label=f"λ={lam:g}")
        axes[1].scatter([float(r["score_total"]) for r in data],[float(r["bootstrap_tv_p95"]) for r in data],
                        s=10,alpha=.55,color=color)
    for ax,y in zip(axes,("Maximum single-flip TV","Bootstrap TV 95th percentile"),strict=True):
        ax.set(xlabel="Absolute total learnability",ylabel=y,xscale="symlog")
    axes[0].legend()
    save(fig,out,"06_probe_noise_sensitivity.png")


def control(results,out):
    path=results/"summary/controlled_metrics.csv"
    if not path.exists():
        return
    data=read_rows(path)
    ensembles=("C0","B1","D0","D1","D2")
    fig,axes=plt.subplots(2,2,figsize=(11.6,7))
    for axis,field,label in zip(axes.flat,("strict","strong_auc","normal_rmse","strong_net_loss"),
            ("Strict no push","Strong push AUC","Full-horizon RMSE [m/s]","Paired net extra loss"),strict=True):
        for arm in ensembles:
            for n,((seed,),seq) in enumerate(sorted(groups([r for r in data if r["arm"]==arm and r["band"]=="2"],("seed",)).items())):
                axis.plot([int(r["update"]) for r in seq],[float(r[field]) for r in seq],"o-" if n==0 else "s--",
                          color=COLORS[arm],label=f"{arm} / {seed}",alpha=.9 if n==0 else .65)
        axis.set(xlabel="Native PPO updates",ylabel=label,xticks=[0,100,250])
    axes[0,0].legend(ncol=2,fontsize=7)
    save(fig,out,"07_controlled_training.png")
    if not any(r["arm"]=="A1" for r in data):
        return
    expo=read_rows(results/"summary/controlled_exposure.csv")
    arms=[a for a in ("D1","A1","A2") if any(r["arm"]==a for r in data)]
    fig,axes=plt.subplots(1,3,figsize=(12.2,5))
    for j,arm in enumerate(arms):
        for axis,source,field,title in zip(axes,(expo,data,data),("start_share","strict","strong_auc"),
                ("Realized task starts","Strict no push at 250","Strong push AUC at 250"),strict=True):
            values=[r for r in source if r["arm"]==arm and (source is expo or r["update"]=="250")]
            means=[avg(float(r[field]) for r in values if int(r["band"])==b) for b in range(3)]
            axis.bar(np.arange(3)+(j-(len(arms)-1)/2)*.24,means,.23,color=COLORS[arm],label=arm)
            axis.set(title=title,xticks=[0,1,2], xticklabels=["0.4", "0.8", "1.2"], xlabel="Evaluation speed [m/s]")
    axes[0].set_xlabel("Speed bands (shown by representative speed)")
    axes[-1].legend()
    save(fig,out,"08_capability_sampling.png")


if __name__=="__main__":
    results=ROOT/"results"
    out=ROOT/"repo/v7/figures"
    out.mkdir(parents=True,exist_ok=True)
    historical(results,out)
    learnability(results,out)
    if (results/"paired_replay/11011/control_steps.npz").exists():
        plot_trace(results,out)
    control(results,out)

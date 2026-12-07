"""Make V2 figures from stored training data, fixed evaluations and recorded states."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from go1study.project import ROOT,load_json,write_json
from tools.v2_stats import load_csv

GROUPS=("B0","B1","B2","B3")
C=dict(zip(GROUPS,("#365d88","#357764","#b06323","#79548c")))
V=(.4,.8,1.2)


def save(fig,name):
    fig.savefig(ROOT/"figures"/name,dpi=120)
    plt.close(fig)


def curve(ax,x,values,label,color):
    samples=np.asarray(values)
    ax.plot(x,samples.mean(0),color=color,label=label)
    if len(samples)>1:
        std=samples.std(0,ddof=1)
        ax.fill_between(x,samples.mean(0)-std,samples.mean(0)+std,color=color,alpha=.14)
    ax.grid(alpha=.22)


def training_rows(phase,seed,group=None):
    base=ROOT/"logs"/phase
    if group:
        base=base/group
    with (base/str(seed)/"course_updates.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def moving_rates(rows,target,num,window=25):
    totals=np.zeros(3,int)
    successes=np.zeros(3,int)
    x,y=[],[]
    for i,r in enumerate(rows[1:],1):
        stats=r["episode_counts_by_speed"]
        totals+=stats[num]
        successes+=stats[target]
        if i%window==0:
            x.append(i)
            y.append(np.divide(successes,totals,out=np.zeros(3,float),where=totals>0))
            totals[:]=0
            successes[:]=0
    return x,np.asarray(y)


def plot_learning(seeds,step):
    fig,axis=plt.subplots(1,3,figsize=(14,6.5),layout="constrained",sharey=True)
    for band,ax in enumerate(axis):
        vals=[moving_rates(training_rows("base",s),"task_success","completed") for s in seeds]
        curve(ax,np.array(vals[0][0])*step/1e6,[v[1][:,band] for v in vals],"Mean ± seed SD","#365d88")
        ax.set(xlabel="Stage 1 environment steps (million)",title=f"{V[band]} m/s speed band")
        ax.legend()
    axis[0].set_ylabel("Task success among completed training episodes")
    save(fig,"stage1_learning.png")

    solid=load_csv(ROOT/"results/efficiency/learning_curve.csv")
    fig,axis=plt.subplots(1,2,figsize=(14,6.5),layout="constrained",sharey=True)
    for g in GROUPS:
        for ax,key in zip(axis,("recovery","recovery_and_survival")):
            results=[sorted([r for r in solid if r["group"]==g and int(r["seed"])==s],
                            key=lambda r:int(r["completed_updates"])) for s in seeds]
            x=[int(r["stage2_environment_steps"])/1e6 for r in results[0]]
            curve(ax,x,[[float(r[key]) for r in batch] for batch in results],g,C[g])
            ax.set(xlabel="Stage 2 environment steps (million)",title=key.replace("_"," ").capitalize())
            ax.legend()
    axis[0].set_ylabel("Fixed a=1.5 evaluation rate")
    save(fig,"stage2_learning.png")

    fig,axis=plt.subplots(2,1,figsize=(13,7.2),layout="constrained",sharex=True,sharey=True)
    for g,ax in zip(("B1","B2"),axis):
        logs=[training_rows("push",s,g) for s in seeds]
        colors=("#365d88","#b06323","#357764")
        bands=(0,1,2) if g=="B2" else (0,)
        for band in bands:
            curve(ax,np.array([r["iteration"] for r in logs[0]])*step/1e6,
                  [[r["caps"][band] for r in log] for log in logs],
                  ("Low","Medium","High")[band] if g=="B2" else "Common cap",colors[band])
        ax.set(ylabel="Push amplitude cap",title=g)
        ax.legend()
    axis[-1].set_xlabel("Stage 2 environment steps (million)")
    save(fig,"b1_b2_course_caps.png")


def plot_outcomes(seeds):
    p=ROOT/"results/push"
    data=load_csv(p/"cells.csv")
    models=load_csv(p/"model_metrics.csv")
    baseline=load_csv(ROOT/"results/v1/model_metrics.csv")
    fig,axes=plt.subplots(1,3,figsize=(14,6.5),layout="constrained",sharey=True)
    for band,ax in enumerate(axes):
        for g in GROUPS:
            selected=[r for r in data if r["group"]==g and r["scene"]=="flat" and int(r["speed_bin"])==band]
            x=sorted({float(r["a"]) for r in selected if float(r["a"])>0})
            samples=[[next(float(r["recovery"]) for r in selected if float(r["a"])==a and int(r["seed"])==seed)
                      for a in x] for seed in seeds]
            curve(ax,x,samples,g,C[g])
            virtual=np.mean([float(r["virtual_stable"]) for r in selected if float(r["a"])==0])
            ax.scatter([0],[virtual],facecolors="white",edgecolors=C[g],marker="o",zorder=4)
        ax.set(xlabel="Amplitude a (open circle: virtual control)",title=f"{V[band]} m/s",ylim=(-.12,1.12))
    axes[0].set_ylabel("Recovery probability")
    axes[-1].legend()
    save(fig,"recovery_by_speed_and_amplitude.png")

    fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout="constrained")
    for ax,(metric,title) in zip(axes.flat,(("recovery_auc","Recovery AUC"),("worst_band_recovery","Worst band"),
            ("normal_rmse","Normal RMSE"),("push_action_delta","Action change per step"),("rough_task","Rough task success"),
            ("ood_task","Shifted dynamics task success"))):
        for i,g in enumerate(GROUPS):
            raw=[float(row[metric]) for row in models if row["group"]==g]
            ax.errorbar(i,np.mean(raw),yerr=np.std(raw,ddof=1),fmt="_",color=C[g],capsize=4)
            ax.scatter(i+np.linspace(-.16,.16,len(raw)),raw,color=C[g],s=20)
        ax.set_xticks(range(4),GROUPS)
        ax.set_title(title)
        ax.grid(axis="y",alpha=.2)
    save(fig,"main_and_ablation.png")

    fig,ax=plt.subplots(figsize=(12,6.3),layout="constrained")
    for g in GROUPS:
        subset=[r for r in models if r["group"]==g]
        ax.scatter([float(r["normal_rmse"]) for r in subset],[float(r["recovery_auc"]) for r in subset],
                   label=g,color=C[g],s=42)
    ax.set(xlabel="Unpushed fixed-horizon RMSE (m/s)",ylabel="Pushed recovery AUC")
    ax.legend()
    ax.grid(alpha=.22)
    save(fig,"normal_recovery_tradeoff.png")

    gates=load_json(ROOT/"results/base_gate.json")["rows"]
    base=[np.mean([r["rmse"] for r in gates if r["seed"]==s]) for s in seeds]
    fig,axes=plt.subplots(1,2,figsize=(13,6.8),layout="constrained")
    ax=axes[0]
    for i,(name,vals) in enumerate((("V1 final",[float(r["normal_rmse"]) for r in baseline]),
                                 ("V2 base",base),("V2 final",[float(r["normal_rmse"]) for r in models]))):
        ax.scatter(i+np.linspace(-.17,.17,len(vals)),vals,color="#365d88")
        ax.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1),fmt="_",color="#b06323",capsize=4)
    ax.set_xticks((0,1,2),("V1 final","V2 base","V2 final"))
    ax.set_ylabel("Normal fixed-horizon RMSE (m/s)")
    ax=axes[1]
    for i,(name,vals) in enumerate((("V1",baseline),("V2",models))):
        ax.scatter(i+np.linspace(-.17,.17,len(vals)),[float(r["normal_task"]) for r in vals],color="#365d88")
    ax.set_xticks((0,1),("V1 final","V2 final"))
    ax.set_ylabel("Unpushed task success across independent runs")
    save(fig,"v1_v2_locomotion_stability.png")


def render():
    from tools.render_traces import draw
    cases=[load_json(ROOT/f"results/push/{g}_404_flat.json") for g in ("B0","B2")]
    assert cases[0]["trace_case"]==cases[1]["trace_case"]
    conditions=cases[0]["trace_case"]
    tick=conditions["start_step"]
    groups=("B0","B2")
    files=[ROOT/r["trace"] for r in cases]
    observations=[]
    for group,path in zip(groups,files):
        rows=load_csv(path.with_suffix(".csv"))
        row=next(r for r in rows if int(r["episode"])==conditions["episode"])
        with np.load(path) as traces:
            assert len(traces["qpos"])==int(row["steps"])
        observations.append({"group":group,"steps":int(row["steps"]),
                             "exposed":row["actual_exposed"]=="True",
                             "failed":row["failed"]=="True","peak_force_N":float(row["force_peak_n"])})
    common=min(obs["steps"] for obs in observations)
    intended=[tick-12,tick+3,tick+24,tick+80]
    if max(intended)<common:
        points=intended
    else:
        points=np.rint(np.linspace(0,common-1,4)).astype(int).tolist()
        longest=max(obs["steps"] for obs in observations)
        points.extend(i for i in (tick+3,tick+24) if common<=i<longest)
    assert len(points)>=4 and len(set(points))==len(points)
    cell_width=480
    row_height=410
    top=90
    canvas=Image.new("RGB",(cell_width*len(points),top+2*row_height),"#19252c")
    writer=ImageDraw.Draw(canvas)
    font_root=Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"
    heading=ImageFont.truetype(str(font_root),28)
    label=ImageFont.truetype(str(font_root),19)
    writer.text((22,14),"Go1 paired disturbance evaluation | seed 404",font=heading,fill="#f1f4f6")
    writer.text((22,49),
                f"{conditions['pair_id']} | target {conditions['command'][0]} m/s | a={conditions['a']} | scheduled push {tick*.02:.2f} s",
                font=label,fill="#bccbd4")
    for j,(group,path,obs) in enumerate(zip(groups,files,observations)):
        valid=[p for p in points if p<obs["steps"]]
        frames,observed=draw(path,valid,scene="S2",title=f"{group} / seed 404",
                             labels=f"{conditions['pair_id']} | v={conditions['command'][0]} m/s | a={conditions['a']}")
        assert observed==valid
        views=dict(zip(valid,frames))
        y=top+j*row_height
        end=obs["steps"]*.02
        writer.text((22,y+4),f"{group} | ended at {end:.2f} s | actual force peak {obs['peak_force_N']:.1f} N",
                    font=label,fill="#f1f4f6")
        for i,point in enumerate(points):
            x=i*cell_width
            picture=views.get(point)
            if picture is None:
                writer.rectangle((x+5,y+42,x+cell_width-5,y+350),fill="#273641")
                writer.text((x+28,y+175),f"Episode ended at {end:.2f} s",font=label,fill="#cbd9de")
            else:
                picture.thumbnail((cell_width-10,324))
                canvas.paste(picture,(x+(cell_width-picture.width)//2,y+49+(324-picture.height)//2))
            writer.text((x+22,y+374),f"t={(point+1)*.02:.2f} s",font=label,fill="#d9e3e8")
    canvas.save(ROOT/"figures/v2_paired_keyframes.png")
    write_json(ROOT/"results/v2_frame_receipt.json",
               {"trace":[str(f.relative_to(ROOT)) for f in files],"ticks":points,"pair":conditions,
                "observed":observations,"source":"native saved states and per-case physical randomization"})



def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--render-only",action="store_true")
    opts=ap.parse_args()
    if opts.render_only:
        return render()
    spec=load_json(ROOT/"configs/v2.json")
    fixed=load_json(ROOT/"configs/v2_training_frozen.json")["budget"]
    plot_learning(spec["formal_seeds"],fixed["environments"]*fixed["steps_per_update"])
    plot_outcomes(spec["formal_seeds"])


if __name__=="__main__":
    main()

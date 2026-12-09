"""Draw experiment figures and retain references to the generating records."""
from collections import defaultdict
import json
from pathlib import Path
from shutil import copy2
from statistics import mean,stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.aggregate import ARMS,SEEDS,read_csv

PALETTE={"F":"#37648d","B":"#368578","G":"#aa5e20","G-R":"#8c4e91"}
ROOT=Path("results/summary")
FIG=Path("figures")


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name,dpi=150,bbox_inches=None)
    plt.close(fig)


def indices():
    return ["0","1","2","3","4","5"]


def heat(ax, values, title, **kw):
    result=ax.imshow(values,origin="lower",**kw)
    ax.set(title=title,xlabel="Yaw bin (width 0.4 rad/s)",ylabel="Forward bin (width 0.5 m/s)",xticks=range(6),yticks=range(6),
           xticklabels=indices(),yticklabels=indices())
    return result


def mechanism():
    figures,axes=plt.subplots(1,3,figsize=(11.3,5.1))
    example=np.zeros((6,6))
    example[2:4,2:4]=1
    expanded=example.copy();expanded[1:5,1:5]=.6
    expanded[2:4,2:4]=1
    box=example.copy();box[1:5,2:4]=.6
    box[2:4,2:4]=1
    grid=example.copy();grid[1,2]=grid[2,1]=.6
    for ax,m,title in zip(axes,(expanded,box,grid),("F · Time-driven","B · Independent marginal","G · Joint four-neighbor"),strict=True):
        heat(ax,m,title,vmin=0,vmax=1,cmap="YlGnBu")
    figures.suptitle("Curriculum update examples · dark initial support, pale newly opened")
    save(figures,"01_curriculum_mechanisms.png")


def curves(trial,training):
    train_fig,a=plt.subplots(figsize=(10.8,5.3))
    test_fig,b=plt.subplots(figsize=(10.8,5.3))
    for arm in ARMS:
        sequences=[]
        for seed in SEEDS:
            r=[x for x in training if x["arm"]==arm and x["seed"]==seed]
            seq=[(x["update"],x["mean_episode_return"]) for x in r if x["mean_episode_return"] is not None]
            sequence=[]
            for n in range(50,r[-1]["update"]+1,25):
                eligible=[v for t,v in seq if n-50<t<=n]
                sequence.append((n,mean(eligible) if eligible else np.nan))
            sequences.append(sequence)
        t=np.array([x[0] for x in sequences[0]])
        data=np.array([[x[1] for x in seq] for seq in sequences])
        m=np.nanmean(data,axis=0);sd=np.nanstd(data,axis=0,ddof=1)
        a.plot(t,m,color=PALETTE[arm],label=arm)
        a.fill_between(t,m-sd,m+sd,color=PALETTE[arm],alpha=.13)
        for seed in SEEDS:
            points=[(int(x["update"]),float(x["success"])) for x in trial
                    if x["scene"]=="main" and x["arm"]==arm and int(x["seed"])==seed]
            b.scatter(*zip(*points,strict=True),color=PALETTE[arm],s=14,alpha=.45)
        by=defaultdict(list)
        for x in trial:
            if x["arm"]==arm and x["scene"]=="main":
                by[int(x["update"])].append(float(x["success"]))
        b.plot(sorted(by),[mean(by[k]) for k in sorted(by)],"o-",color=PALETTE[arm],label=arm)
    a.set(xlabel="PPO update",ylabel="Native return per completed episode",title="Training · seed mean ± SD")
    b.set(xlabel="PPO update",ylabel="Joint success rate",title="Fixed held-out grid · three training seeds")
    a.legend();b.legend()
    save(train_fig,"02_training_reward.png")
    save(test_fig,"09_fixed_grid_learning.png")


def support(grid):
    fig,axes=plt.subplots(2,3,figsize=(12.4,8))
    seen=[int(r["first_open_update"]) for r in grid if r["first_open_update"]]
    limit=max(seen,default=1)
    for i,name in enumerate(("B","G")):
        for j,seed in enumerate(SEEDS):
            arr=np.full((6,6),np.nan)
            for row in grid:
                if row["arm"]==name and int(row["seed"])==seed and row["first_open_update"]:
                    arr[int(row["vx_bin"]),int(row["yaw_bin"])]=int(row["first_open_update"])
            im=heat(axes[i,j],arr,f"{name} / {seed}",vmin=0,vmax=max(1,limit),cmap="viridis")
    for axis in axes.ravel():
        axis.set_facecolor("#e4e9ef")
    fig.colorbar(im,ax=axes[:,2],label="First open PPO update",shrink=.9)
    fig.subplots_adjust(wspace=.32,hspace=.37,left=.09,right=.91,top=.92,bottom=.10)
    fig.savefig(FIG/"03_actual_box_grid_progress.png",dpi=150);plt.close(fig)


def final_grid(updates):
    fig,axes=plt.subplots(2,3,figsize=(12.9,8.15))
    for j,arm in enumerate(("F","B","G")):
        allrows=[]
        for seed in SEEDS:
            allrows.extend(read_csv(Path("results/formal")/f"{arm}_{seed}"/f"{updates:04d}"/"main.csv"))
        for i,field in enumerate(("rmse_v","rmse_yaw")):
            arr=np.zeros((6,6))
            for x,y in np.ndindex(6,6):
                arr[x,y]=mean(float(r[field]) for r in allrows if int(r["vx_bin"])==x and int(r["yaw_bin"])==y)
            vmax=(3.0,2.4)[i]
            img=heat(axes[i,j],arr,arm+" · "+("forward [m/s]" if i==0 else "yaw [rad/s]"),
                     cmap="magma_r",vmin=0,vmax=vmax)
            fig.colorbar(img,ax=axes[i,j],fraction=.045,pad=.02)
    save(fig,"04_final_tracking_error_heatmaps.png")


def bars(trial,updates):
    primary=(("main","success","Joint grid success"),("main","coverage","Eligible grid coverage"))
    general=(("straight","success","Straight tracking"),("slope","success","Slope tracking"),
             ("push","recovered","Push recovery and survival"),("noise0","success","Noise test (0×)"),
             ("noise1","success","Noise test (1×)"),("noise2","success","Noise test (2×)"))

    for dimensions,size,spec,filename in (
        ((1,2),(11.3,5.3),primary,"05_success_and_coverage.png"),
        ((2,3),(13.5,8.0),general,"10_generalization_scenarios.png"),
    ):
        fig,axes=plt.subplots(*dimensions,figsize=size)
        for ax,(sc,metric,title) in zip(axes.flat,spec,strict=True):
            for i,arm in enumerate(ARMS):
                values=[float(x[metric]) for x in trial if x["arm"]==arm and int(x["update"])==updates and x["scene"]==sc]
                assert len(values)==3
                ax.bar(i,mean(values),yerr=stdev(values),color=PALETTE[arm],width=.7,alpha=.75,capsize=3)
                ax.scatter([i-.07,i,i+.07],values,c="#282b30",s=20,zorder=5)
            ax.set(title=title,ylim=(0,1.12),xticks=range(4),xticklabels=ARMS,ylabel="Fraction")
        save(fig,filename)

    f,axes=plt.subplots(1,2,figsize=(10.8,5.2))
    for ax,field,label in zip(axes,("action_change","success"),("Episode action variation","Joint success rate"),strict=True):
        for seed in SEEDS:
            all_={r["arm"]:float(r[field]) for r in trial if int(r["seed"])==seed and r["scene"]=="main" and int(r["update"])==updates}
            ax.plot([0,1],[all_["G"],all_["G-R"]],"o-",label=str(seed))
        ax.set(xticks=[0,1],xticklabels=["G","G-R"],ylabel=label,title="Paired training seeds")
    axes[0].legend()
    save(f,"06_action_penalty_ablation.png")


def main():
    FIG.mkdir(exist_ok=True)
    config=json.loads(Path("configs/frozen.json").read_text())
    n=config["training"]["updates"]
    trial=read_csv(ROOT/"per_seed.csv")
    training=[json.loads(r) for r in (ROOT/"training.jsonl").read_text().splitlines()]
    mechanism();curves(trial,training);support(read_csv(ROOT/"training_commands.csv"));final_grid(n);bars(trial,n)
    source=Path("results/formal/G_101")/f"{n:04d}"
    for scene,index in (("straight","07"),("slope","08")):
        png=source/f"{scene}_frames.png"
        if not png.exists():
            raise FileNotFoundError(f"Verified render required: {png}")
        copy2(png,FIG/f"{index}_{scene}_keyframes.png")
    index=(
        ("01_curriculum_mechanisms.png","课程规则示意","curriculum/method.py"),
        ("02_training_reward.png","训练奖励曲线","results/summary/training.jsonl"),
        ("03_actual_box_grid_progress.png","B/G 的开放步序","results/summary/training_commands.csv"),
        ("04_final_tracking_error_heatmaps.png","各格固定时域误差","results/formal 各模型最后一轮 main.csv"),
        ("05_success_and_coverage.png","联合成功率与有效区域覆盖率","results/summary/per_seed.csv"),
        ("06_action_penalty_ablation.png","G 与 G-R 配对","results/summary/per_seed.csv"),
        ("07_straight_keyframes.png","平地真实回放",str(source/"straight_frames.npz")),
        ("08_slope_keyframes.png","斜坡真实回放",str(source/"slope_frames.npz")),
        ("09_fixed_grid_learning.png","固定测试集的学习曲线","results/summary/per_seed.csv"),
        ("10_generalization_scenarios.png","直行、复杂地形、扰动和噪声","results/summary/per_seed.csv"),
    )
    text=["# 图片和数据来源","","| 图 | 内容 | 底层数据或实现 |","|---|---|---|"]
    text.extend(f"| [{name}]({name}) | {label} | {raw} |" for name,label,raw in index)
    (FIG/"FIGURE_INDEX.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

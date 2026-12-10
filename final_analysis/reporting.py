"""Assemble the revised evidence report and the course PDF from checked results."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
import csv
import json
import unicodedata

import pymupdf as pdf

from final_analysis.audit import OUT, STAT, SEEDS, METHODS, read, table
from paper_course import report as prior

OUTPUT=OUT/"report"
TITLE=prior.TITLE
RESULT_SOURCE="stats/SCENARIO_BY_SEED.csv；stats/GROUP_STATS.csv；stats/PAIR_CI.csv"
FIGURES={
 "F01_outcomes.png":("图5　五方法的互斥结局","stats/SCENARIO_BY_SEED.csv"),
 "F02_signed_speed.png":("图6　十二个有符号速度档的成功、跌倒及误差","stats/STRATA_BY_SEED.csv；stats/STRATA_GROUP.csv"),
 "F03_matched_grid_delta.png":("图7　匹配回合的逐格差值","stats/MATCHED_FINAL.csv；stats/MATCHED_CELLS.csv"),
 "F04_diagnostic_traces.png":("图8　高速前进和后退的真实测量轨迹","stats/DIAGNOSTIC_BY_EPISODE.csv；raw/{BASE,B,G}_101/steps.npz"),
 "F05_diagnostic_keyframes.png":("图9　高速前进工况的实际仿真关键帧","FRAME_INDEX.json；raw/frames/"),
 "F06_learning_profile.png":("图3　四检查点学习曲线和三个种子的 AUC","stats/SCENARIO_BY_SEED.csv；stats/STRATA_GROUP.csv"),
 "F07_exposure.png":("图4　实际控制步暴露及正权重格","stats/EXPOSURE_REGIONS.csv；stats/FIRST_POSITIVE_SNAPSHOT.csv"),
 "F08_robustness_errors.png":("图10　斜坡、推力、噪声的连续指标","stats/GROUP_STATS.csv；stats/PUSH_MATCHED.csv"),
 "old:01_framework.png":("图1　四卡采集和共享课程状态","paper_course/integration.py"),
 "old:02_box_vs_grid.png":("图2　矩形边缘分布与联合网格","paper_course/curriculum.py"),
 "old:06_area_thresholds.png":("图12　不同误差阈值下的控制面积","stats/AREA_THRESHOLDS.csv"),
 "old:09_ablation.png":("图11　动作变化惩罚消融","stats/PAIR_CI.csv；stats/SCENARIO_BY_SEED.csv"),
 "old:10_fundamental_keyframes.png":("附图 A1　平地固定测试关键帧","paper_course/reports/FIGURE_FRAMES_fundamental.json"),
 "old:11_slope_keyframes.png":("附图 A2　斜坡固定测试关键帧","paper_course/reports/FIGURE_FRAMES_slope.json"),
}

@dataclass
class Page:
    title: str
    text: str
    figures: tuple=()
    grid: tuple=()

class Evidence:
    def __init__(self):
        self.groups={(r["method"],r["scenario"],int(r["phase"]),r["metric"]):r for r in table(STAT/"GROUP_STATS.csv")}
        self.strata={(r["method"],int(r["phase"]),r["stratum"],r["level"],r["metric"]):r for r in table(STAT/"STRATA_GROUP.csv")}
        self.pairs={(r["comparison"],r["scenario"],r["metric"]):r for r in table(STAT/"PAIR_CI.csv")}
        self.contributions={(r["method"],r["level"]):r for r in table(STAT/"SPEED_CONTRIBUTIONS.csv")}
        self.regions={(r["method"],r["level"]):r for r in table(STAT/"REGION_CONTRIBUTIONS.csv")}
        self.transitions=table(STAT/"REGION_TRANSITIONS.csv")
        self.diag={(r["method"],float(r["vx"])):r for r in table(STAT/"DIAGNOSTIC_BY_SPEED.csv")}
        self.detailed=table(STAT/"DIAGNOSTIC_BY_EPISODE.csv")
        self.exposure=table(STAT/"EXPOSURE_REGIONS.csv")
        self.conditional=table(STAT/"CONDITIONAL_POSTURE.csv")
        self.cost=table(STAT/"TRAINING_COST.csv")
        self.audit=read(STAT/"AUDIT.json")
    def val(self,m,k,scene="expanded",phase=100):
        return float(self.groups[m,scene,phase,k]["mean"])
    def fmt(self,m,k,scene="expanded",phase=100,percent=False,places=2):
        r=self.groups[m,scene,phase,k]; f=100 if percent else 1
        return f"{float(r['mean'])*f:.{places}f}±{float(r['sample_sd'])*f:.{places}f}"+("%" if percent else "")
    def pair(self,comp,k,scene="expanded",factor=1):
        x=self.pairs[comp,scene,k]
        return f"{float(x['mean'])*factor:+.2f} [{float(x['ci95_lo'])*factor:+.2f}, {float(x['ci95_hi'])*factor:+.2f}]"
    def s(self,m,part,level,k):
        return float(self.strata[m,100,part,level,k]["mean"])
    def count(self,m,before,after):
        return sum(int(r["count"]) for r in self.transitions if (r["method"],r["baseline"],r["course"])==(m,before,after))
    def contribution(self,m,v):
        return 100*float(self.contributions[m,v]["success_contribution_mean"])
    def exp(self,m,p,region,k="fraction"):
        return mean(float(r[k]) for r in self.exposure if (r["method"],r["phase"],r["region"])==(m,str(p),region))
    def diag_count(self,m,v,*labels):
        r=self.diag[m,v]
        return sum(int(r.get(k) or 0) for k in labels)
    def pose(self,m,cohort,k):
        return mean(float(x[k]) for x in self.conditional if (x["method"],x["stratum"])==(m,cohort))
    def pose_contribution(self,m,k):
        return mean(int(x["episodes"])*float(x[k])/1440 for x in self.conditional if (x["method"],x["stratum"])==(m,"fall_to_tracking_failure"))
    def cell(self,m,v,y):
        rows=table(STAT/"COMMAND_CELLS.csv")
        return sum(int(x["success_count"]) for x in rows if (x["method"],x["phase"],float(x["vx"]),float(x["yaw"]))==(m,"100",v,y))

def main_table(e):
    header=("方法","成功 %","面积","存活 %","跌倒 %","纵速 RMSE","偏航 RMSE","横滚 °","俯仰 °")
    measures=(("success",True),("area",False),("survival",True),("fall",True),("rmse_v",False),("rmse_yaw",False),("roll",False),("pitch",False))
    return (header,*((m,*(e.fmt(m,k,percent=p).replace("%","") for k,p in measures)) for m in METHODS))

def pair_table(e):
    return (("差值 X−Y","成功率 · pp","面积 · m·rad/s²","存活率 · pp","横滚 · °","俯仰 · °"),
            *((c,e.pair(c,"success",factor=100),e.pair(c,"area"),e.pair(c,"survival",factor=100),e.pair(c,"roll"),e.pair(c,"pitch"))
              for c in ("B vs A","G vs A","B vs BASE","G vs BASE","G vs B","G-R vs G")))

def result_pages(e):
    base,b,g="BASE","B","G"
    pose = f"""与 BASE 相比，B、G 的存活率分别高 {e.pair('B vs BASE','survival',factor=100)} 和 {e.pair('G vs BASE','survival',factor=100)} 个百分点。横滚、俯仰均有所下降。姿态误差只对有效控制步求均方根，跌倒后缺失的姿态没有填补。该结果受回合结局和轨迹长度影响。

在两种方法均成功的同一批配对回合中，B 与 G 横滚差的三种子均值分别为 {e.pose(b,'both_success','roll_rmse_deg'):+.2f}°、{e.pose(g,'both_success','roll_rmse_deg'):+.2f}°。其中原本跌倒后来存活未达标的配对，占 B/G 横滚总降低量的 {100*e.pose_contribution(b,'roll_rmse_deg')/float(e.pairs['B vs BASE','expanded','roll']['mean']):.0f}%/{100*e.pose_contribution(g,'roll_rmse_deg')/float(e.pairs['G vs BASE','expanded','roll']['mean']):.0f}%。这是按观测结局做的描述性分解，未识别保守运动的因果贡献。

B、G 的全程偏航 RMSE 分别较 BASE 变化 {e.pair('B vs BASE','rmse_yaw')}、{e.pair('G vs BASE','rmse_yaw')} rad/s。该指标包含跌倒后的既定误差惩罚。高转向档原数据另报成功率和跌倒率，避免只看一个误差数字。所有补充区间为三种子、df=2 的探索性 95% 区间，未作多重检验校正。"""
    dslow=("OVERALL_STILL","LONGITUDINAL_STILL_TURNING","LONGITUDINAL_STILL_LATERAL_MOTION")
    diag=f"""每种方法 144 支，三个训练种子，各取 24 个命令、两个冻结初始种子。记录每个控制步的机体系与世界系速度、姿态、动作、足部接触和 16 项原始奖励。分析只读有效步，前两秒从稳态速度分类中去除。图8选用预先固定的训练种子 101、初始种子 604001、偏航 +0.25 rad/s。

G 在 +2.25、+2.75 m/s 的 48 支中无跌倒、无达标。两档稳态平均纵速分别为 {float(e.diag[g,2.25]['post_2s_mean_body_vx']):+.3f} 和 {float(e.diag[g,2.75]['post_2s_mean_body_vx']):+.3f} m/s。{e.diag_count(g,2.25,*dslow)+e.diag_count(g,2.75,*dslow)}/48 属整体或纵向近静止，其余为反向。近静止仍可出现转向、侧移和脚部切换。观测到的是策略输出后的实际行为，无法由此判断它是否显式选择了避险。

同一初始条件下，G 在 −2.75 m/s 的 24 支中有 {e.diag_count(g,-2.75,'TRACKED')} 支达标。在代表回放中，持续负向纵速、累计机体系纵向位移和足部交替接触共同支持真实后退步态。BASE 在同一例也能后退，但未满足联合误差门槛。正式 −2.75 m/s、+0.25 rad/s 格，B 和 G 各有 {e.cell(b,-2.75,.25)}/30 达标，BASE {e.cell(base,-2.75,.25)}/30。该格有高速与稳定并存的证据，也保留未达标的回合。"""
    learning=f"""按固定检查点预算比例积分，25%–100% 的扩展成功率归一 AUC 为 A {e.val('A','success','learning_auc')*100:.2f}%、B {e.val(b,'success','learning_auc')*100:.2f}%、G {e.val(g,'success','learning_auc')*100:.2f}%、G-R {e.val('G-R','success','learning_auc')*100:.2f}%。25% 检查点，B 与 G 已为 {e.val(b,'success',phase=25)*100:.2f}%、{e.val(g,'success',phase=25)*100:.2f}%，A 为 {e.val('A','success',phase=25)*100:.2f}%。预算归一积分只覆盖有权重可评的 25%–100%。

正式运行每模型 206,438,400 环境步。A、B、G、G-R 的平均训练墙钟依次为 {', '.join(f"{mean(float(r['elapsed_seconds']) for r in e.cost if r['method']==m):.1f}" for m in METHODS[1:])} s，对应四卡用时见统计表。墙钟受实际运行条件和接触计算负载影响。"""
    exposure=f"""B、G 在首个 25% 检查点已分别开放平均 {e.exp(b,25,'all','positive_cells'):.0f}、{e.exp(g,25,'all','positive_cells'):.0f} 格，实际初始区外暴露分别 {100*e.exp(b,25,'outside_initial'):.1f}%、{100*e.exp(g,25,'outside_initial'):.1f}%。G 同期的高速前进与高速后退暴露分别 {100*e.exp(g,25,'fast_forward'):.1f}% 和 {100*e.exp(g,25,'fast_backward'):.1f}%，最终增长为 {100*e.exp(g,100,'fast_forward'):.1f}% 和 {100*e.exp(g,100,'fast_backward'):.1f}%。这里记录的是按训练步计的累计暴露。

课程开放按最近一次可见快照计，无法由 13 个快照恢复精确首次开放步号。B 的联合权重是边缘权重乘积。G 到末段平均 {e.exp(g,100,'all','saturated_cells'):.1f} 格饱和，最终有效面积仅 {e.val(g,'area'):.2f} m·rad/s²。早期大幅开放与前后向暴露不对称可观察，现有设计无法判断提前开放是否导致后来高速失败。"""
    region=f"""B、G 相对旧基线少跌倒的匹配回合有两种去向。原本跌倒变为存活但跟踪失败分别 {e.count(b,'FALL','TRACKING_FAILURE')}、{e.count(g,'FALL','TRACKING_FAILURE')} 支，原本跌倒变为达标分别 {e.count(b,'FALL','SUCCESS')}、{e.count(g,'FALL','SUCCESS')} 支。困难联合区内 B、G 跌倒率相对 BASE 分别变化 {float(e.regions[b,'high_joint']['delta_fall_mean'])*100:+.2f} 与 {float(e.regions[g,'high_joint']['delta_fall_mean'])*100:+.2f} 个百分点。

G 的最终总体成功率比 BASE 低 {abs(100*(e.val(g,'success')-e.val(base,'success'))):.2f} 个百分点。按整个网格分母，单独 +1.75 m/s 档贡献 {e.contribution(g,'1.75'):+.2f} 个百分点，−2.75 m/s 档贡献 {e.contribution(g,'-2.75'):+.2f} 个百分点。高速但非高速转向区贡献 {100*float(e.regions[g,'speed_only']['success_contribution_mean']):+.2f} 个百分点。速度档与联合区是两种分解，各自内部可相加。逐格采用绝对差不超过 10 个百分点为近似保持的描述口径。"""
    srows=[e.fmt(m,"success",percent=True) for m in METHODS]
    results=f"""三种子均值±样本标准差。扩展指令每方法 4320 个回合，面积为 144 格中成功比例≥0.8 的格数乘 0.25 m·rad/s²。纵速 RMSE 单位 m/s；偏航 RMSE 单位 rad/s。数值异常各组均为零。A 完整存活仍仅 {srows[1]} 联合成功，说明低跌倒和低姿态误差可以与运动失败并存。主指标一直是联合跟踪与有效面积。"""
    speed=f"""三个偏航难度按 |ω| 分为 ≤0.75、1.25–1.75、≥2.25 rad/s。高转向档偏航 RMSE 在 BASE、B、G 依次为 {e.s(base,'yaw','high','rmse_yaw'):.3f}、{e.s(b,'yaw','high','rmse_yaw'):.3f}、{e.s(g,'yaw','high','rmse_yaw'):.3f} rad/s，跌倒率为 {100*e.s(base,'yaw','high','fall'):.2f}%、{100*e.s(b,'yaw','high','fall'):.2f}%、{100*e.s(g,'yaw','high','fall'):.2f}%。数据按有符号速度和方向保留每种子的结果。G 的后退与前进联合成功率分别为 {100*e.s(g,'direction','backward','success'):.2f}% 和 {100*e.s(g,'direction','forward','success'):.2f}%。"""
    robust=f"""BASE、B、G 在所选 7° 斜坡、两倍噪声和受推恢复均达满分。斜坡纵速 RMSE 为 {', '.join(f"{e.val(m,'rmse_v','slope'):.3f}" for m in (base,b,g))} m/s，受推后为 {', '.join(f"{e.val(m,'post_push_rmse_v','push'):.3f}" for m in (base,b,g))} m/s，两倍噪声为 {', '.join(f"{e.val(m,'rmse_v','noise2'):.3f}" for m in (base,b,g))} m/s。连续指标保留有推和无推条件，两者按同一命令、方向和初始化配对。

在第 5 秒开始沿世界系 y 轴施加正或负半正弦力，持续 8 控制步即 0.16 s。名义峰值 130 N，离散记录实际绝对峰值 127.502 N，足时回合实际冲量绝对值 13.327 N·s。未到施力时刻的失败回合仍保留。逐步恢复时间只可从每模型原归档的一支代表回合读取，初始化并不全相同，因此仅描述，不作全体比较。"""
    ablation=f"""G-R 相对 G，归一到每个有效控制步的动作变化差为 {e.pair('G-R vs G','action_step')}。联合成功率差为 {e.pair('G-R vs G','success',factor=100)} 个百分点，面积差为 {e.pair('G-R vs G','area')} m·rad/s²。动作变化在三个种子上有升有降。纵速和上下文相同条件的姿态结果也无稳定方向，完整动作变化、逐种子值和配对区间见统计表。"""
    original=prior.pages()
    head=f"""基于 Unitree Go1、MuJoCo Playground 和原生 Brax PPO 实现作者公开代码的加权自适应指令课程，比较无课程、矩形、网格及动作变化惩罚消融。此前完成 12 次正式训练，本轮在原始记录上独立复算，并用最终权重补充 432 个高速诊断回合。

矩形和网格课程明显优于共同困难任务下的无课程对照。相对已验收的旧基线，课程组在固定扩展测试中跌倒更少，偏航误差更低，控制面积和联合成功率没有稳定提高。高速前进诊断显示，网格策略往往纵向近静止或仍在转向，部分高速后退回合则真实达标。

关键词　足式机器人、强化学习、指令课程、运动稳定性、Brax PPO

学号 [待填写]　姓名 [待填写]　赛道 A"""
    retained=[Page(p.title,p.text.replace("原使命令","原生命令"),tuple("old:"+f for f in p.figures)) for p in original[1:7]]
    return [
        Page("摘要与关键词",head),*retained,
        Page("7　学习效率",learning,("F06_learning_profile.png",)),
        Page("8　课程开放与真正采样",exposure,("F07_exposure.png",)),
        Page("9　正式性能与四类结局",results,("F01_outcomes.png",),main_table(e)),
        Page("10　前后向和转向难度",speed,("F02_signed_speed.png",)),
        Page("11　匹配回合与控制区域",region,("F03_matched_grid_delta.png",)),
        Page("12　高速失败的实际行为",diag,("F04_diagnostic_traces.png",)),
        Page("13　高速前进仿真关键帧","预先确定的三个同工况实例使用训练种子 101、初始种子 604001。各行按本回合有效长度的四个固定比例选帧，时间标签给出实际物理时刻。结束后的帧不会进入比较。动作变化和机体系速度应结合阅读，单帧或起终点弦长无法代表转向中的纵向运动。",("F05_diagnostic_keyframes.png",)),
        Page("14　稳定性与配对不确定性",pose,(),pair_table(e)),
        Page("15　有限工况的多场景结果",robust,("F08_robustness_errors.png",)),
        Page("16　奖励消融",ablation,("old:09_ablation.png",)),
        Page("17　复现结论与局限","""本项目复现了无课程对照、相互独立的矩形边缘采样、按作者源码加权更新的联合网格、格内均匀采样和有效控制区域指标。保持 Go1 原生重采样事件，以旧命令已获反馈归一计分，四卡统一聚合。本项目为二维 Go1/JAX 适配，作者使用不同机器人、任务维度和仿真训练条件。

相同扩展预算下，矩形与网格课程都改善了基础步态和联合跟踪。三种子结果未显示网格稳定优于矩形，也未支持两种课程稳定超越旧官方基线。差异区间跨零无法证明等效或非劣效。真实新增证据是困难指令的跌倒减少和偏航误差下降，以及高速前进不足与部分高速后退工况收益并存。高速保守表现可能与任务分布或反馈相关，现有数据无法孤立因果。

技术、对照、消融、数据溯源和交付均达到预定要求。控制范围相对可靠基线的提升目标仍缺证据。本研究为仿真课程机制复现，在线系统辨识和真机迁移没有在本项目评估。""",("old:06_area_thresholds.png",)),
        Page("参考文献",next(p.text for p in original if p.title=="参考文献")),
        Page("附录 A　图像与原始证据","基础平地和斜坡均保留至少四张真实回放关键帧。图号、数据文件、运行种子、具体工况和帧索引见 FIGURE_INDEX.csv 与 FRAME_INDEX.json。正式逐回合数据与课程记录保留在原 paper_course/data 目录，新增回放单独保存在 final_analysis/raw。",("old:10_fundamental_keyframes.png","old:11_slope_keyframes.png")),
        Page("附录 B　复跑与 AI 使用声明","""从提交包读取冻结配置与原始数据。按 README 可复跑汇总与图表。独立重算核验 2510 个原实验文件、91500 个正式与参照评估回合、15 个完整导出回放。导出模型 1000 步加载验证属于可执行性测试，跟踪质量单列。

AI 工具使用声明（待提交人核对）：Codex 协助源码对照、服务器执行、独立统计、数据查验、仿真回放、制图和报告修订。指标来自逐回合数据，关键帧来自实际仿真。统计复核参考 Scientific Agent Skills 的程序指引，见 arXiv:2609.00065。学号和姓名保留待填写。""")
    ]

def pretty_table(grid):
    head,*rest=grid
    return "\n".join("| "+" | ".join(row)+" |" for row in (head,tuple("---" for _ in head),*rest))

def image_path(name):
    return (Path("paper_course/figures")/name.removeprefix("old:")) if name.startswith("old:") else OUT/"figures"/name

def image_md(name):
    return ("../../paper_course/figures/" if name.startswith("old:") else "../figures/")+name.removeprefix("old:")

def render(pages):
    OUTPUT.mkdir(exist_ok=True)
    md=["# "+TITLE,""]
    doc=pdf.open()
    font=pdf.Font(fontfile=str(prior.FONTPATH))
    ink=(.08,.15,.19)
    figure_index=[]
    for index,b in enumerate(pages,1):
        page=doc.new_page(width=595,height=842)
        page.draw_rect((0,0,595,64),color=None,fill=(.91,.96,.94))
        writer=pdf.TextWriter(page.rect)
        writer.append((48,39),"UNITREE GO1  /  四足机器人强化学习课程作业",font,10)
        writer.append((48,99),b.title,font,22)
        md.extend(["## "+b.title,"",b.text,""])
        y=132
        if index==1:
            for line in prior.wrap(TITLE,font,21,499):
                writer.append((48,y),line,font,21)
                y+=31
            y+=18
        for line in prior.wrap(b.text,font,10.8,499):
            if line:
                writer.append((48,y),line,font,10.8)
            y+=16.2 if line else 10
        if b.grid:
            md.extend([pretty_table(b.grid),""])
            col=499/len(b.grid[0])
            for i,row in enumerate(b.grid):
                h=27 if len(row)==6 else 23
                page.draw_rect((48,y-10,547,y+h-10),color=None,fill=((.88,.94,.92) if i==0 else ((.97,.98,.98) if i%2 else (1,1,1))))
                for j,value in enumerate(row):
                    size=8.4
                    while font.text_length(value,fontsize=size)>col-6:
                        size-=.2
                        assert size>=6.2,value
                    writer.append((51+j*col,y+3),value,font,size)
                y+=h
            y+=14
        for f,name in enumerate(b.figures):
            path=image_path(name)
            title,source=FIGURES[name]
            remaining=len(b.figures)-f
            card=min(342,(772-y)/remaining-24)
            assert card>=133,(b.title,y,card)
            page.insert_image((48,y,546,y+card),filename=str(path),keep_proportion=True)
            y+=card+11
            writer.append((48,y),title,font,9)
            y+=16
            md.extend([f"![{title}]({image_md(name)})",f"数据来源  {source}",""])
            figure_index.append(dict(image=str(path),figure_title=title,report_page=index,data_source=source))
        assert y<780,(b.title,y)
        page.draw_line((48,793),(547,793),color=(.72,.79,.76),width=.7)
        writer.append((48,814),"仿真验证 · 最终课程报告",font,8)
        writer.append((503,814),f"{index:02d} / {len(pages):02d}",font,8)
        writer.write_text(page,color=ink)
    body=sum(not b.title.startswith("附录") for b in pages)
    assert 12<=body<=20 and len(pages)-body==2
    doc.set_metadata(dict(title=TITLE,subject="Go1 adaptive command curriculum · final analysis"))
    path=OUTPUT/"REPORT.pdf"
    doc.save(path,garbage=4,deflate=True)
    doc.close()
    (OUTPUT/"REPORT.md").write_text("\n".join(md).rstrip()+"\n")
    with (OUT/"FIGURE_INDEX.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(figure_index[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(figure_index)
    preview=OUT/"control/pdf_previews"
    preview.mkdir(exist_ok=True)
    normalize=lambda t:"".join(unicodedata.normalize("NFKC",t).split())
    with pdf.open(path) as check:
        assert len(check)==len(pages)
        for i,(page,b) in enumerate(zip(check,pages,strict=True)):
            assert normalize(b.title) in normalize(page.get_text()),(i,b.title)
            image=page.get_pixmap(matrix=pdf.Matrix(.52,.52),alpha=False)
            image.save(preview/f"page-{i+1:02d}.jpg",jpg_quality=58)
    return dict(pdf_pages=len(pages),body_pages=body,appendices=len(pages)-body,figure_citations=len(figure_index))

def write_audit(e):
    a=e.audit
    cs=table(STAT/"BASE_DRIFT_SUMMARY.csv")
    ds=Counter((r["old"],r["new"]) for r in table(STAT/"BASE_DRIFT.csv"))
    rows=(("种子","扫描扩展达标","最终扩展达标","扩展结局改变","纵速 RMSE 绝对差中位数"),*
          ((x["seed"],x["old_success"],x["new_success"],x["changed"],f"{float(x['median_v_difference']):.4f}") for x in cs if x["scenario"]=="expanded"))
    scan=pretty_table(rows)
    transitions="、".join(f"{x} → {y} {n} 支" for (x,y),n in sorted(ds.items()))
    counts="、".join(f"{name} {value:,} 行" for name,value in a["recalculated_prior_summary_rows"].items())
    report=f"""# 原始结果独立核验

## 原件和口径

在旧提交 `1cdc30d98062f597e481029ce788701476d989b8` 的产物上运行 [audit.py](audit.py)。先核对原账本 {a['archive_hashes']:,} 个文件的字节数与 SHA-256。依据冻结清单独立生成命令与初始化种子序列，对 {a['formal_episodes']:,} 个已有评估回合逐行检查。正式终点的五种方法各有 3 个训练种子、144 格、10 个初始化，共 4320 回合。同一条件以命令、测试种子和训练种子对应，未将回合作为独立训练复制。

完整存活且纵速 RMSE≤0.30 m/s、偏航 RMSE≤0.35 rad/s 判为成功，完整存活但未达门槛单列，跌倒和数值异常互斥。以格内≥8/10 达标计入有效面积，单格面积 0.25 m·rad/s²。固定时域误差沿用原失败惩罚，姿态仅用有效步。最终权重逐模型比对训练检查点记录、评估回执和导出记录；同训练种子的初始网络哈希一致。曲线和热图源文件由 FIGURE_INDEX 指向。

独立重算与原表对齐 {counts}。以往学习 AUC 只报告跟踪与面积，本轮补列存活 AUC。全部主结果保持原正式口径。

## 旧基线扫描与最终复评

{scan}

6 个基础运动数据文件的逐回合结局分类均一致，两个版本各 780/780。扫描和终测旧基线模型哈希、命令网格、初始化和评估参数相同。扫描清单与最终清单顶层还包含训练反馈与冻结元数据差异，这些字段未改变扩展扫描的命令生成和判分参数。

扩展类别迁移可定位到具体回合。{transitions}。净成功变化为 +2/4320，主要类别变化发生在跌倒与存活未达标之间。有些回合变化涉及终止步和实际 RMSE 数值，单凭重新套同一阈值不能解释。扫描与最终运行均缺同一扩展回合的逐步对拍和逐回合初始物理数组，无法从既有原件确定首次物理分歧、编译或精度因素。扫描与终测各自保留；论文主表只取最终共同清单。

- [逐回合差异](stats/BASE_DRIFT.csv) · [扫描对照](stats/BASE_DRIFT_SUMMARY.csv)
- [种子结果及配对区间](stats/SCENARIO_BY_SEED.csv) · [配对表](stats/PAIR_CI.csv)
- [原始文件账本](../paper_course/reports/RAW_FILE_MANIFEST.csv) · [冻结配置](../paper_course/configs/frozen.json)

## TorchScript 与复现证据

15 个既有导出模型的参数归一化与动作证据在各自 comparison.npz 中，已复核存档哈希、权重对应、1000 步真实回放和同输入动作误差。匹配 Brax 最高 FP32 推理精度的最大归档误差为 {a['maximum_export_absolute_action_difference']:.3g}，容差 2e-6。GPU 默认精度差值单列在账本。完整回放是加载与运行证据，跟踪成功仍按正式 RMSE 和终态判定。原导出文件均未重建。
"""
    (OUT/"RAW_RESULT_AUDIT.md").write_text(report.rstrip()+"\n")

def write_analysis(e,pages):
    rows=main_table(e); pair=pair_table(e)
    titles={"7　学习效率","8　课程开放与真正采样","10　前后向和转向难度","11　匹配回合与控制区域","12　高速失败的实际行为",
            "14　稳定性与配对不确定性","15　有限工况的多场景结果","16　奖励消融","17　复现结论与局限"}
    out=["# 最终实验分析","",
          "## 正式性能", "",pretty_table(rows),"",
          "均值±三个独立训练种子的样本标准差。面积单位 m·rad/s²，纵速 RMSE 为 m/s，偏航 RMSE 为 rad/s。相同的 4320 回合结构用于五种方法。","",
          "## 主要配对", "",pretty_table(pair),"",
          "差值使用相同训练种子配对。括号为未作多重校正的双侧 95% t 区间，样本单位为训练种子（n=3）。联合成功率和面积为原主指标，其余为探索性补充。",""]
    for p in pages:
        if p.title in titles:
            out.extend(["## "+p.title.split("　",1)[-1],"",p.text,""])
    out.extend(["## 数据入口","",
                "- 各速度档、三个偏航档与四个互斥联合区的逐种子结果见 [STRATA_BY_SEED.csv](stats/STRATA_BY_SEED.csv)。",
                "- 144 格逐回合迁移见 [MATCHED_FINAL.csv](stats/MATCHED_FINAL.csv)，匹配同初始种子和指令。按速度的总体贡献见 [SPEED_CONTRIBUTIONS.csv](stats/SPEED_CONTRIBUTIONS.csv)。",
                "- 所有补充回放另见 [DIAGNOSTIC_BY_EPISODE.csv](stats/DIAGNOSTIC_BY_EPISODE.csv)，原始轨迹由 [FRAME_INDEX.json](FRAME_INDEX.json) 和诊断包定位。回放终态不回填原正式表。",
                "- 15 个模型的独立验证见 [EXPORTS.csv](stats/EXPORTS.csv)。派生统计应与 [原件审计](RAW_RESULT_AUDIT.md) 一起阅读。",""])
    (OUT/"FINAL_ANALYSIS.md").write_text("\n".join(out).rstrip()+"\n")

def main():
    evidence=Evidence()
    pages=result_pages(evidence)
    write_audit(evidence)
    write_analysis(evidence,pages)
    info=render(pages)
    (OUT/"REPORT_QA.json").write_text(json.dumps(info,indent=2)+"\n")

if __name__=="__main__":
    main()

"""Render stored diagnostic poses without advancing the simulator."""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from paper_course.nominal_assay import Recorder
from final_analysis.audit import table,read

ROOT=Path("final_analysis")

def render():
    fixed=read(ROOT/"protocol.json")["diagnostic"]["representative"]
    cfg=read("paper_course/configs/frozen.json")
    init=cfg["eval_seed_first"]+fixed["sample_offset"]
    env=Recorder("straight",cfg["eval_options"],1,"jax")
    model=env.mj_model
    model.vis.global_.offwidth=1280; model.vis.global_.offheight=720
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    camera.distance=2.7; camera.azimuth=112; camera.elevation=-19
    output=ROOT/"raw"/"frames"
    output.mkdir(exist_ok=True)
    result=[]
    with mujoco.Renderer(model,height=720,width=1280) as display:
        for direction in ("forward","backward"):
            vx,yaw=fixed[direction]
            for method in ("BASE","B","G"):
                folder=ROOT/"raw"/f"{method}_{fixed['train_seed']}"
                rows=table(folder/"episodes.csv")
                idx,= [i for i,r in enumerate(rows) if (float(r["vx"]),float(r["yaw"]),int(r["seed"]))==(vx,yaw,init)]
                with np.load(folder/"steps.npz") as raw:
                    steps=int(rows[idx]["steps"])
                    assert steps>0
                    points=[int((steps-1)*fraction) for fraction in (.15,.35,.6,.85)]
                    poses,speeds,controls=(raw[k] for k in ("qpos","qvel","ctrl"))
                    for frame,tick in enumerate(points,1):
                        data.qpos[:]=poses[tick,idx]
                        data.qvel[:]=speeds[tick,idx]
                        data.ctrl[:]=controls[tick,idx]
                        mujoco.mj_forward(model,data)
                        camera.lookat[:]=data.qpos[:3]
                        display.update_scene(data,camera=camera)
                        file=output/f"{direction}_{method}_{frame}.png"
                        assert cv2.imwrite(str(file),cv2.cvtColor(display.render(),cv2.COLOR_RGB2BGR))
                        result.append(dict(file=str(file),direction=direction,method=method,training_seed=fixed["train_seed"],
                          initialization=init,vx=vx,yaw=yaw,episode=idx,tick=tick,time_s=(tick+1)*.02,
                          source=str(folder/"steps.npz"),stop=rows[idx]["stop"]))
    (output/"INDEX.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    render()

"""Render saved physical states with their exact randomized model parameters."""
import argparse
import json
import os
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image,ImageDraw

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base,go1_constants
from go1study.project import ROOT,config,load_json,write_json


DYNAMICS=("geom_friction","body_ipos","body_mass","qpos0","dof_frictionloss","dof_armature","hfield_size","hfield_data")
STATE=("qpos","qvel","xfrc_applied","mocap_pos","mocap_quat")


def draw(path,indices,*,scene,title,labels):
    data=np.load(path,allow_pickle=False)
    settings=config()["evaluation"]
    xml=go1_constants.task_to_xml("rough_terrain" if scene=="S3" else "flat_terrain")
    model=mujoco.MjModel.from_xml_string(xml.read_text(),assets=base.get_assets())
    for name in DYNAMICS:
        np.copyto(getattr(model,name),data[name])
    model.dof_damping[6:]=0.5
    model.actuator_gainprm[:,0]=35.
    model.actuator_biasprm[:,1]=-35.
    model.vis.global_.offwidth=settings["render_width"]
    model.vis.global_.offheight=settings["render_height"]
    stage=mujoco.MjData(model)
    mujoco.mj_setConst(model,stage)
    count=len(data["qpos"])
    ticks=[max(0,min(tick,count-1)) for tick in indices]
    states=[SimpleNamespace(data=SimpleNamespace(**{k:data[k][t] for k in STATE})) for t in ticks]
    option=mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE]=True
    rendered=mjx_env.render_array(model,states,settings["render_height"],settings["render_width"],camera="track",scene_option=option)
    frames=[]
    for native,image in zip(indices,rendered):
        tick=max(0,min(native,count-1))
        picture=Image.fromarray(image)
        writer=ImageDraw.Draw(picture)
        writer.rectangle((10,12,770,40),fill="black")
        txt=f"{title} | {labels} | t={(tick+1)*.02:.2f}s"
        if native>=count:
            txt+=" | last saved state"
        writer.text((18,19),txt,fill="white")
        frames.append(picture)
    return frames,ticks


def collage(frames,path,rows=2):
    width=1920
    height=1080 if rows>1 else 720
    canvas=Image.new("RGB",(width,height),(28,34,41))
    cell=(width//2,height//rows)
    for i,image in enumerate(frames):
        image=image.copy()
        image.thumbnail(cell)
        canvas.paste(image,((i%2)*cell[0]+(cell[0]-image.width)//2,(i//2)*cell[1]+(cell[1]-image.height)//2))
    canvas.save(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    trace=ROOT/"results/traces"
    fig=ROOT/"figures"
    if args.smoke:
        source=trace/"B0_9001_S2.npz"
        frames,_=draw(source,[0],scene="S2",title="Development smoke",labels="Saved S2 state")
        frames[0].save(fig/"go1_smoke_replay.png")
        return
    index={}
    for scene,filename in (("S2","push_keyframes.png"),("S3","rough_keyframes.png")):
        src=trace/f"B2_101_{scene}.npz"
        status=load_json(ROOT/"results/episodes"/f"B2_101_{scene}.json")
        case=status["case_zero"]
        if scene=="S2":
            push=case["start_step"]
            indices=[push-10,push+3,push+18,push+55]
            labels=f"v={case['command'][0]:.1f} m/s; a={case['a']:g}; scheduled push at 5s"
        else:
            n=len(np.load(src)["qpos"])
            indices=np.rint(np.linspace(0,n-1,4)).astype(int).tolist()
            labels=f"v={case['command'][0]:.1f} m/s; official rough terrain"
        with np.load(src) as archive:
            count = len(archive["qpos"])
        sequence_clipped = any(tick >= count for tick in indices)
        if sequence_clipped:
            indices = np.rint(np.linspace(0, count-1, min(4, count))).astype(int).tolist()
            labels += "; episode stopped early"
        frames,used=draw(src,indices,scene=scene,title="B2 / seed 101",labels=labels)
        collage(frames,fig/filename)
        index[filename]={"trace":str(src.relative_to(ROOT)),"requested_ticks":indices,"rendered_ticks":used,
                         "stopped_before_requested_window": sequence_clipped}
    pair=[]
    requested=case_tick=round(5/.02)+18
    for group in ("B0","B2"):
        src=trace/f"{group}_101_S2.npz"
        side,used=draw(src,[requested],scene="S2",title=f"{group} / seed 101",labels="same manifest episode 0")
        pair.extend(side)
        index[group]={"requested_tick":requested,"rendered_tick":used[0],"trace":str(src.relative_to(ROOT))}
    collage(pair,fig/"compare_B0_vs_B2_push.png",1)
    write_json(ROOT/"results/figure_trace_receipt.json",{"backend":os.environ.get("MUJOCO_GL"),"images":index,"comparison_tick":case_tick})


if __name__=="__main__":
    main()


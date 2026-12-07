"""Sample-efficiency evaluation and replay of already recorded test states."""
import os
import subprocess
import sys

from go1study.project import ROOT
from tools.v2_efficiency import main as efficiency


def main():
    efficiency()
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    mesa="/file_storage01/home/weiyu/lanyi/projects/go2_ts/vendor/mesa/usr/lib/x86_64-linux-gnu"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[0],MUJOCO_EGL_DEVICE_ID=devices[0],
             MUJOCO_GL="egl",LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH","")+":"+mesa)
    with (ROOT/"logs/M5-render-egl.log").open("w") as log:
        a=subprocess.run([sys.executable,"-m","tools.v2_plots","--render-only"],env=env,stdout=log,stderr=subprocess.STDOUT)
    if a.returncode!=0:
        env.update(MUJOCO_GL="osmesa",LD_LIBRARY_PATH=mesa+":"+os.environ.get("LD_LIBRARY_PATH",""))
        with (ROOT/"logs/M5-render-osmesa.log").open("w") as log:
            subprocess.run([sys.executable,"-m","tools.v2_plots","--render-only"],env=env,stdout=log,
                           stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()

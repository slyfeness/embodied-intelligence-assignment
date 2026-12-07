"""Verify the official V0.2.0 render-array path with a real Go1 model."""
import argparse
import os
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base, go1_constants
from go1study.project import ROOT, config, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.parse_args()
    settings = config()["evaluation"]
    xml = go1_constants.task_to_xml("flat_terrain")
    model = mujoco.MjModel.from_xml_string(xml.read_text(), assets=base.get_assets())
    model.vis.global_.offwidth = settings["render_width"]
    model.vis.global_.offheight = settings["render_height"]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    frame = mjx_env.render_array(
        model, SimpleNamespace(data=data), settings["render_height"], settings["render_width"], camera="track"
    )
    if np.std(frame) < 2:
        raise RuntimeError("Go1 native rendering produced a blank image")
    output = ROOT / "figures/go1_render_probe.png"
    Image.fromarray(frame).save(output)
    write_json(ROOT / "results/render_probe.json", {
        "backend": os.environ.get("MUJOCO_GL"), "width": frame.shape[1], "height": frame.shape[0],
        "contrast_sd": float(np.std(frame)), "image": "figures/go1_render_probe.png",
    })
    (ROOT / "results/render_check.md").write_text(
        "# Go1 离屏渲染\n\n"
        f"Playground v0.2.0 的 render_array 已用 {os.environ.get('MUJOCO_GL')} "
        f"输出 {frame.shape[1]}×{frame.shape[0]} 的原版 Go1。"
        "图像与数值检查见 figures/go1_render_probe.png 和 results/render_probe.json。\n"
    )


if __name__ == "__main__":
    main()


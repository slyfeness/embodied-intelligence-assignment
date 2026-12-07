"""Select evaluation settings using only the full-budget B0 development policy."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import warp

from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import EvaluationGo1, Simulator, make_cases
from go1study.project import ROOT, config, digest, load_json, write_json


def layouts(settings, scene):
    ev = settings["evaluation"]
    if scene == "S2":
        return [{"amplitude": magnitude} for magnitude in ev["push_amplitudes"]]
    return [{"spawn": spawn, "terrain_scale": scale}
            for spawn, scale in zip(ev["rough_spawn_xy"], ev["rough_height_scales"])]


def checkpoint():
    directory = ROOT / "logs/train/B0/9001"
    receipt = load_json(directory / "receipt.json")
    assert receipt["group"] == "B0" and receipt["seed"] == 9001 and receipt["phase"] == "development"
    assert receipt["environment_steps"] == load_json(ROOT / "configs/training_budget.json")["environment_steps"]
    path = directory / "final.pt"
    assert digest(path) == receipt["checkpoint_sha256"]
    return path, receipt


def calibrate_scene(scene, smoke=False):
    settings = config()
    warp.config.kernel_cache_dir = str(ROOT / "cache/warp")
    ev = settings["evaluation"]
    layout_list = layouts(settings, scene)
    out = ROOT / "results" / ("calibration_smoke" if smoke else "calibration")
    out.mkdir(parents=True, exist_ok=True)
    if smoke:
        policy, n = ROOT / "logs/smoke/B0/9001/final.pt", ev["smoke_episodes"]
        layout_list = layout_list[:1]
    else:
        policy, _ = checkpoint()
        n = ev["calibration_episodes"]
    actor = load_actor(policy)
    readings = []
    for idx, layout in enumerate(layout_list):
        scale = layout.get("terrain_scale", 1.0)
        output = out / f"{scene}_{idx:02d}.csv"
        rows = []
        if output.exists() and not smoke:
            with output.open() as old_result:
                rows = list(csv.DictReader(old_result))
            if len(rows)!=n or [int(x["episode"]) for x in rows]!=list(range(n)):
                raise RuntimeError(f"Incomplete existing calibration candidate {output}")
            timing = {"reused_saved_csv":True}
            previous_log = ROOT / "logs" / f"calibration_{scene}_first.log"
            if previous_log.exists():
                for line in previous_log.read_text().splitlines():
                    if line.startswith(f"{scene} {{'candidate': {idx},"):
                        for key in ("first_step_seconds","reset_seconds","evaluation_seconds"):
                            match=re.search(r"'" + key + r"': ([0-9.eE+-]+)",line)
                            if match:
                                timing[key]=float(match[1])
            hits = sum(row["success"]=="True" for row in rows)
        else:
            env = EvaluationGo1(settings, scene, n, scale)
            items = make_cases(settings, env, layout, scene, n, ev["seed"]+1000+int(scene[-1]))
            sim = Simulator(settings, scene, items, scale)
            data, _, timing = sim.simulate(actor, horizon=430 if smoke else None)
            rows, _ = summarize(data, items, settings, scene, sim.env.dt)
            with output.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            hits = int(sum(row["success"] for row in rows))
        reading = {"candidate":idx, "parameters":layout, "successes":hits,
                   "episodes":len(rows), "success_rate":hits/len(rows),
                   "source":str(output.relative_to(ROOT)), **timing}
        print(scene, reading, flush=True)
        readings.append(reading)
    lower, upper = ev["target_band"]
    good = [r for r in readings if lower <= r["success_rate"] <= upper]
    mid = (lower + upper) / 2
    best = min(good or readings, key=lambda r: (abs(r["success_rate"]-mid), r["candidate"]))
    write_json(out / f"{scene}_selection.json", {"checkpoint": str(policy), "checkpoint_sha256": digest(policy),
                                                "candidates": readings, "picked": best, "in_target_band": bool(good)})
    return best


def freeze():
    settings = config()
    ev = settings["evaluation"]
    cp, dev = checkpoint()
    path = ROOT / "configs/eval_manifest.json"
    receipt = ROOT / "results/eval_manifest_receipt.json"
    if path.exists():
        if not receipt.exists() or digest(path) != load_json(receipt)["sha256"]:
            raise RuntimeError("Existing frozen manifest failed receipt verification")
        return
    selections = {name: load_json(ROOT / "results/calibration" / f"{name}_selection.json") for name in ("S2","S3")}
    assert all(x["checkpoint_sha256"] == dev["checkpoint_sha256"] for x in selections.values())
    frozen = {"calibration_group":"B0", "calibration_seed":9001, "eval_seed":ev["seed"],
              "evaluation_physics":load_json(ROOT / "configs/eval_physics.json"),
              "study_config_sha256":digest(ROOT / "configs/study.json"),
              "calibration_checkpoint_sha256":dev["checkpoint_sha256"], "scenes":{}}
    for scene in ("S1","S2","S3","S4"):
        layout = selections[scene]["picked"]["parameters"] if scene in selections else {}
        if scene == "S4":
            layout = {"floor_friction":ev["ood_friction"],"nominal_torso_added_mass":ev["ood_torso_added_mass"]}
        env = EvaluationGo1(settings, scene, ev["episodes"], layout.get("terrain_scale",1))
        items = make_cases(settings, env, layout, scene, ev["episodes"], ev["seed"]+int(scene[-1]))
        frozen["scenes"][scene] = {"layout": layout, "items": items}
    write_json(path, frozen)
    write_json(receipt, {"sha256":digest(path), "calibration_models":1, "development_seed":9001,
                         "formal_policy_outputs_used":0, "episodes_per_scene":ev["episodes"],
                         "scene_ids":list(frozen["scenes"])})
    text = ["# 场景难度标定","",f"仅使用 B0/9001 的完整预算最终模型，SHA-256 `{dev['checkpoint_sha256']}`。正式结果不参与标定。",
            "目标区间为 40%–70%。区间内选离区间中点最近的候选；若全部不在区间，按预定同一规则取最近并标为未达目标。",
            "", "| 场景 | 候选配置 | 成功回合 | 试验回合 | 成功率 | 是否选中 |", "|---|---|---:|---:|---:|---|"]
    for scene, result in selections.items():
        for reading in result["candidates"]:
            chosen = "选中" if reading["candidate"] == result["picked"]["candidate"] else ""
            text.append(f"| {scene} | `{reading['parameters']}` | {reading['successes']} | {reading['episodes']} | {reading['success_rate']:.1%} | {chosen} |")
        if not result["in_target_band"]:
            text.append(f"| {scene} | 未找到 40%–70% 档位 | — | — | — | 采用最接近预设目标的真实候选 |")
    text.extend(["", f"正式评估清单 SHA-256 `{digest(path)}`。标定组和正式测试使用不同随机种子。",
                 "S3 保留原版高度场图案和模型，候选只改变高度缩放与固定出生区域。S2 如选中大于 3 的幅值，属于训练幅值域外的固定压力测试。"])
    (ROOT / "results/calibration.md").write_text("\n".join(text)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=["S2","S3"])
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.freeze:
        if args.smoke:
            p.error("Smoke cannot freeze evaluation")
        freeze()
    elif args.scene:
        calibrate_scene(args.scene,args.smoke)
    else:
        p.error("Choose calibration scene or freeze")


if __name__ == "__main__":
    main()


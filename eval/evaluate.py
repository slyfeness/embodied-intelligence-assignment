"""Run only the frozen Go1 test manifest for formal model evaluation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import warp

from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import EvaluationGo1, Simulator, make_cases
from go1study.project import ROOT, config, digest, load_json, write_json


def paths(group, seed):
    return ROOT / "logs/train" / group / str(seed) / "final.pt"


def run_checkpoint(args):
    settings = config()
    warp.config.kernel_cache_dir = str(ROOT / "cache/warp")
    ev = settings["evaluation"]
    if args.smoke:
        frozen = {"scenes": {}}
        for scene in ("S1", "S2", "S3", "S4"):
            if args.scene and args.scene != scene:
                continue
            layout = {"amplitude": 1.0} if scene == "S2" else ({"spawn": [0.,0.], "terrain_scale": 1.0} if scene == "S3" else {})
            env = EvaluationGo1(settings, scene, ev["smoke_episodes"], layout.get("terrain_scale",1))
            frozen["scenes"][scene] = {"layout": layout, "items": make_cases(settings, env, layout, scene, ev["smoke_episodes"], ev["seed"])}
        result_root = ROOT / "results/eval_smoke"
        frozen_sha = None
        checkpoint = args.checkpoint or ROOT / "logs/smoke" / args.group / str(args.seed) / "final.pt"
    else:
        manifest = ROOT / "configs/eval_manifest.json"
        frozen_sha = digest(manifest)
        frozen = load_json(manifest)
        if (frozen["study_config_sha256"] != digest(ROOT / "configs/study.json") or
                frozen["evaluation_physics"] != load_json(ROOT / "configs/eval_physics.json")):
            raise RuntimeError("Runtime evaluation configuration differs from frozen manifest")
        receipt = load_json(ROOT / "results/eval_manifest_receipt.json")
        if frozen_sha != receipt["sha256"]:
            raise RuntimeError("The fixed evaluation manifest was modified")
        checkpoint = args.checkpoint or paths(args.group, args.seed)
        dest = ROOT / "results/episodes"
        result_root = dest if args.limit is None else ROOT / "results/verification"
        if args.limit is None and checkpoint != paths(args.group, args.seed):
            raise RuntimeError("Formal results must use the designated final checkpoint")
    model = load_actor(checkpoint)
    result_root.mkdir(parents=True, exist_ok=True)
    for scene, part in frozen["scenes"].items():
        if args.scene and args.scene != scene:
            continue
        destination = result_root / f"{args.group}_{args.seed}_{scene}.csv"
        if destination.exists() and destination.with_suffix(".json").exists() and not args.limit:
            continue
        capture = (args.group in ("B0", "B2") and args.seed == 101 and scene in ("S2", "S3")
                   and not args.smoke and args.limit is None) or args.smoke
        items = part["items"][:args.limit] if args.limit else part["items"]
        sim = Simulator(settings, scene, items, part["layout"].get("terrain_scale", 1.0))
        metrics, states, timing = sim.simulate(model, trace=capture, horizon=args.horizon)
        rows, _ = summarize(metrics, items, settings, scene, sim.env.dt)
        with destination.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        trace_path = None
        if states is not None:
            root = ROOT / "results/traces"
            root.mkdir(exist_ok=True)
            trace_path = root / f"{args.group}_{args.seed}_{scene}.npz"
            n = rows[0]["steps"]
            for key in ("qpos", "qvel", "ctrl", "xfrc_applied", "mocap_pos", "mocap_quat"):
                states[key] = states[key][:n]
            np.savez_compressed(trace_path, **states)
        write_json(destination.with_suffix(".json"), {
            "group": args.group, "seed": args.seed, "scenario": scene, "rows": len(rows), "checkpoint": str(checkpoint),
            "manifest_sha256": frozen_sha, "checkpoint_sha256": digest(checkpoint), "case_zero": items[0],
            "constraint_workspace_rows": int(sim.env._config.njmax),
            "trace": str(trace_path) if trace_path else None, **timing,
        })
        print(f"{args.group}/{args.seed} {scene} n={len(rows)} seconds={timing['evaluation_seconds']:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="B0", choices=["B0","B1","B2","B3"])
    p.add_argument("--seed", type=int, default=9001)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--scene", choices=["S1", "S2", "S3", "S4"])
    p.add_argument("--limit", type=int)
    p.add_argument("--horizon", type=int)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.horizon is not None and not args.smoke:
        p.error("The formal evaluation horizon is fixed")
    run_checkpoint(args)


if __name__ == "__main__":
    main()


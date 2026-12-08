"""Retrospectively score all five immutable V2 Stage 1 checkpoints."""
import argparse
import os

from eval import evaluate
from go1study.project import ROOT, config, digest, load_json
from tools.v2_grid import run_grid

V2 = ROOT.parent / "v2-20261207"
SEEDS = (404, 505, 606, 707, 808)
MANIFEST_SHA = "20cff04b83c4130b54e1f60e79b12a4ccfe8a58127d4a6b193287f3574c4bd86"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    assert digest(ROOT / "configs/eval_manifest_v2.json") == MANIFEST_SHA
    assert digest(V2 / "configs/eval_manifest_v2.json") == MANIFEST_SHA
    if args.seed is None:
        run_grid("V3-M1-base", [(str(s), "tools.v3_m1", ["--seed", str(s)]) for s in SEEDS])
        return
    import warp
    warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    seed = args.seed
    checkpoint = V2 / "logs/base" / str(seed) / "final.pt"
    assert digest(checkpoint) == load_json(V2 / "results/base_gate.json")["checkpoint_sha256"][str(seed)]
    evaluate.checkpoint_path = lambda _: checkpoint
    evaluate.destination_key = lambda _: ROOT / "results/m1" / f"BASE_{seed}"
    args.phase, args.group, args.variant, args.scenario = "v1", "BASE", "v2-base", ["flat"]
    args.smoke = args.progress_update = args.diagnostic_rough_iterations = args.trace = False
    args.device = "cuda:0"
    evaluate.run(args, config())


if __name__ == "__main__":
    main()

"""Compare independent CPU rough-terrain trials and freeze the cleared configuration."""
import argparse
import csv
from math import isfinite
import re
from statistics import mean

from go1study.project import ROOT, digest, load_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--solver-iterations", type=int, default=16)
    args = parser.parse_args()
    cap = args.solver_iterations
    dest = ROOT / "results/rough_protocol.json"
    if dest.exists():
        raise FileExistsError(dest)

    manifest = ROOT / "configs/dev_eval_manifest_v2.json"
    physics = ROOT / "configs/eval_physics.json"
    frozen = load_json(ROOT / "configs/v2_training_frozen.json")
    spec = load_json(ROOT / "configs/v2.json")
    sizes = spec["cases_per_cell"]
    seeds = spec["development_seeds"]
    jobs = sorted((ROOT / "logs").glob(f"M4-rough-cpu-diag-{args.job}_*.log"))
    assert len(jobs) == len(seeds) * 3
    pattern = re.compile(r"overflow|opt.ccd_iterations|non-finite|FloatingPointError", re.I)
    alerts = [{"file": str(log.relative_to(ROOT)), "line": i}
              for log in jobs for i, line in enumerate(log.read_text().splitlines(), 1)
              if pattern.search(line)]
    pairs = []
    receipts = []
    for seed in seeds:
        collections = []
        for limit, repeat in ((cap, "a"), (cap, "b"), (2 * cap, "a")):
            prefix = f"{frozen['variant']}_{seed}_ccd384_jax_{repeat}_solver{limit}_rough"
            result = ROOT / "results/dev" / prefix
            raw = result.with_suffix(".csv")
            source = result.with_suffix(".json")
            info = load_json(source)
            assert info["manifest_sha256"] == digest(manifest)
            checkpoint = ROOT / "logs/dev" / frozen["variant"] / str(seed) / "final.pt"
            assert info["checkpoint_sha256"] == digest(checkpoint)
            assert (info["backend"], info["device"], info["rough_solver_iterations"]) == ("jax", "cpu", limit)
            with raw.open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == sizes == info["rows"]
            assert [int(row["episode"]) for row in rows] == list(range(sizes))
            for row in rows:
                for metric in ("fixed_horizon_rmse", "roll_rms_deg", "pitch_rms_deg", "tracking_reward_full_horizon"):
                    if not isfinite(float(row[metric])):
                        alerts.append({"file": str(raw.relative_to(ROOT)), "episode": row["episode"], "metric": metric})
            collections.append(rows)
            receipts.append({"seed": seed, "repeat": repeat, "iterations": limit, "csv_sha256": digest(raw),
                             "record": str(source.relative_to(ROOT)), "eval_seconds": info["evaluation_seconds"]})
        first, second, tighter = collections
        for test, compared in (("same_setting_repeat", second), ("double_solver_cap", tighter)):
            # An exact repeat establishes determinism of the diagnostic on the selected CPU backend.
            pairs.append({"seed": seed, "cases": sizes, "test": test,
                          "exact_rows": first == compared,
                          "task_disagreements": sum(x["task_success"] != y["task_success"] for x, y in zip(first, compared)),
                          "survival_disagreements": sum(x["survived"] != y["survived"] for x, y in zip(first, compared)),
                          "mean_abs_rmse_change": mean(abs(float(x["fixed_horizon_rmse"]) - float(y["fixed_horizon_rmse"]))
                                                       for x, y in zip(first, compared))})
    valid = not alerts and all(
        pair["task_disagreements"] <= 1 and pair["survival_disagreements"] <= 1
        and (pair["test"] != "same_setting_repeat" or pair["exact_rows"])
        for pair in pairs
    )
    receipt = {"validated": valid, "iterations": [cap, 2 * cap], "pairs": pairs,
               "warnings": alerts, "backend": "jax", "device": "cpu", "job": args.job,
               "iteration_parameter": "mjModel.opt.iterations", "ccd_iterations": 384,
               "workspace_sha256": digest(ROOT / "configs/runtime_capacity.json"), "sources": receipts}
    if not valid:
        write_json(ROOT / f"results/rough_protocol_cpu_{args.job}_unqualified.json", receipt)
        raise SystemExit("CPU rough diagnostics exceeded the numerical threshold")
    config = load_json(physics)
    config.update(backend="jax", rough_solver_iterations=cap, device="cpu")
    write_json(physics, config)
    receipt["formal_physics_sha256"] = digest(physics)
    write_json(dest, receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()

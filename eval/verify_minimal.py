"""Load one trusted checkpoint and evaluate one full-horizon Go1 trial."""
import argparse
import csv
import json
from pathlib import Path

from eval.run import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/frozen.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", type=int, default=20, help="Index in the fixed straight-line cohort")
    parser.add_argument("--smoke", action="store_true", help="Use the fixed development cohort")
    args = parser.parse_args()
    config_file = Path("configs/development.json") if args.smoke else args.config
    config = json.loads(config_file.read_text())
    case_file = config_file.with_name(config_file.stem + "_cases.json")
    cohort = json.loads(case_file.read_text())["cases"]["straight"]
    if not 0 <= args.case < len(cohort):
        parser.error("--case is outside the fixed cohort")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output folder")
    manifest = {"cases": {"straight": [cohort[args.case]]}}
    evaluate(args.checkpoint, ["straight"], manifest, config, args.out)
    with (args.out / "straight.csv").open(newline="") as file:
        row, = csv.DictReader(file)
    keys = ("vx", "yaw", "steps", "stop", "success", "rmse_v", "rmse_yaw",
            "roll_rmse_deg", "pitch_rmse_deg", "action_change")
    print(json.dumps({key: row[key] for key in keys}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

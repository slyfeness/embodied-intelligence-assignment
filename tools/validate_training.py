"""Recompute the course decisions from complete episode ledgers."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from go1study.project import ROOT, config, load_json, write_json
from go1study.scheduler import CapScheduler


def verify_run(folder, settings, group, updates, steps, episode_length):
    receipt = load_json(folder / "receipt.json")
    course = settings["course"]
    schedule = CapScheduler(course, settings["groups"][group]["caps"])
    recorded = [json.loads(line) for line in (folder / "course_updates.jsonl").read_text().splitlines()]
    if len(recorded) != updates+1:
        raise RuntimeError(f"Course update count mismatch: {folder}")
    seen = exposed = impulses = planned = postwarm = 0
    previous_control_step = 0
    env_ids = set()
    dt = .02
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as handle:
        entries = iter(handle)
        line = next(entries, None)
        row = json.loads(line) if line else None
        for iteration in range(1, updates+1):
            while row is not None and row["iteration"] == iteration:
                step = row["control_step"]
                if step != previous_control_step:
                    if step < previous_control_step:
                        raise RuntimeError(f"Out of order episode stream: {folder}")
                    env_ids.clear()
                if row["env"] in env_ids or (step-1)//steps+1 != iteration:
                    raise RuntimeError(f"Duplicate or misaligned episode in {folder}")
                env_ids.add(row["env"])
                previous_control_step = step
                eligible = row["steps"] >= course["success_length_fraction"]*episode_length
                success=eligible and row["tracking_over_horizon"] >= course["success_tracking_fraction"]
                if success!=row["success_label"]:
                    raise RuntimeError(f"Training success label mismatch: {folder}")
                slot=row["speed_bin"]
                after_warmup=(step-row["steps"]) >= updates*steps*settings["command"]["ramp_budget_fraction"]
                if row["planned_push"] and not after_warmup:
                    raise RuntimeError(f"Episode scheduled for push in the warm-up: {folder}")
                postwarm+=after_warmup
                planned+=row["planned_push"]
                if not math.isclose(row["cap_at_episode_end"],recorded[iteration-1]["caps"][slot],abs_tol=1e-6):
                    raise RuntimeError(f"Ending cap mismatch: {folder}")
                force_seen=False
                for event in row["events"]:
                    absolute = step-row["steps"]+event["step"]
                    if absolute <= updates*steps*settings["command"]["ramp_budget_fraction"]:
                        raise RuntimeError(f"Perturbation before the end of warm-up: {folder}")
                    expected=recorded[(absolute-1)//steps]["caps"][slot]
                    if not (0<=event["a"]<=event["cap"]+1e-6 and abs(event["cap"]-expected)<1e-6):
                        raise RuntimeError(f"Event amplitude or cap mismatch: {folder}")
                    if len(event["force_N"])>event["duration_steps"]+1:
                        raise RuntimeError(f"Invalid force trace length: {folder}")
                    if abs(dt*sum(event["force_N"])-event["actual_impulse_Ns"])>1e-5:
                        raise RuntimeError(f"Impulse mismatch: {folder}")
                    force_seen |= any(abs(value)>course["force_epsilon"] for value in event["force_N"])
                    impulses+=1
                if force_seen!=row["experienced_force"]:
                    raise RuntimeError(f"Actual force flag mismatch: {folder}")
                schedule.register(slot,success,force_seen)
                seen+=1
                exposed+=force_seen
                line=next(entries,None)
                row=json.loads(line) if line else None
            chosen=schedule.maybe_update(iteration)
            if not np.allclose(schedule.caps,recorded[iteration]["caps"],atol=1e-6,rtol=0):
                raise RuntimeError(f"Recomputed caps differ at update {iteration}: {folder}")
            observed=recorded[iteration]["decision"]
            if (chosen is None)!=(observed is None) or (chosen is not None and (
               chosen.seen!=observed["seen"] or chosen.successes!=observed["successes"] or chosen.acted!=observed["acted"])):
                raise RuntimeError(f"Recomputed course decision differs at update {iteration}: {folder}")
        if row is not None:
            raise RuntimeError(f"Unexpected ledger tail: {folder}")
    if seen!=receipt["completed_episodes"] or exposed!=receipt["exposed_episodes"]:
        raise RuntimeError(f"Episode totals differ from the checkpoint receipt: {folder}")
    return {"group":group,"seed":receipt["seed"],"finished_episodes":seen,"exposed_episodes":exposed,
            "episodes_started_after_warmup":postwarm,"episodes_scheduled_for_push":planned,
            "exact_event_impulses_in_finished_episodes":impulses,"decisions_checked":updates//course["cadence"],
            "status":"verified"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    settings=config()
    training=settings["training"]
    if args.smoke:
        phases=[(g,9001) for g in settings["groups"]]
        updates=training["smoke_updates"]
        path=ROOT/"logs/smoke"
    else:
        phases=[(g,s) for g in settings["groups"] for s in training["seeds"]] + [("B0",9001)]
        updates=load_json(ROOT/"configs/training_budget.json")["updates"]
        path=ROOT/"logs/train"
    length=load_json(ROOT/"results/source_audit.json")["episode_length"]
    rows=[]
    for g,s in phases:
        row=verify_run(path/g/str(s),settings,g,updates,training["steps"],length)
        print(json.dumps(row),flush=True)
        rows.append(row)
    dest=ROOT/"results"/("training_validation_smoke.json" if args.smoke else "training_validation.json")
    write_json(dest,rows)


if __name__=="__main__":
    main()


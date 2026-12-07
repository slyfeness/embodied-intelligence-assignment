"""Write a complete compact episode ledger from actual physics steps."""
import gzip
import json
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from go1study.environment import PACKET_COLUMNS


class EpisodeLedger:
    def __init__(self, folder, scheduler, episode_length, dt):
        self.course = scheduler
        self.length = episode_length
        self.dt = dt
        self.episodes = gzip.open(folder / "episodes.jsonl.gz", "wt", compresslevel=3)
        self.updates = (folder / "course_updates.jsonl").open("w", buffering=1)
        self.current = defaultdict(list)
        self.active = {}
        self.total_episodes = 0
        self.exposed_episodes = 0
        self.event_total = 0
        self.steps = 0
        self.updates.write(json.dumps({"iteration": 0, "caps": scheduler.caps.tolist()}) + "\n")

    def consume(self, rollout, iteration):
        index = {name: i for i, name in enumerate(PACKET_COLUMNS)}
        for slice_ in rollout:
            self.steps += 1
            event_ids = np.flatnonzero(slice_[:, index["event_start"]])
            for env in event_ids:
                row = slice_[env]
                dur = int(row[index["duration_steps"]])
                event = {
                    "step": int(row[index["episode_step"]]),
                    "a": float(row[index["event_a"]]),
                    "cap": float(row[index["event_cap"]]),
                    "duration_seconds": float(row[index["duration_s"]]),
                    "duration_steps": dur,
                    "direction": row[index["dir_x"]:index["dir_y"]+1].tolist(),
                    "force_N": [],
                }
                self.current[int(env)].append(event)
                self.active[int(env)] = event
                self.event_total += 1
            for env in list(self.active):
                piece = self.active[env]
                piece["force_N"].append(float(slice_[env, index["signed_force_n"]]))
                if len(piece["force_N"]) >= piece["duration_steps"] + 1 or slice_[env, -2]:
                    piece["actual_impulse_Ns"] = self.dt * sum(piece["force_N"])
                    del self.active[env]
            for env in np.flatnonzero(slice_[:, -2]):
                row = slice_[env]
                elapsed = int(row[index["episode_step"]])
                track = float(row[index["tracking_sum"]]) / self.length
                actual = bool(row[index["exposed"]])
                planned = bool(row[index["eligible"]])
                slot = int(row[index["bin"]])
                success = elapsed >= self.course.params["success_length_fraction"] * self.length and track >= self.course.params["success_tracking_fraction"]
                self.course.register(slot, success, actual)
                result = {
                    "env": int(env), "control_step": self.steps, "iteration": iteration, "speed_bin": slot,
                    "vx": float(row[index["vx"]]), "steps": elapsed, "tracking_over_horizon": track,
                    "cap_at_episode_end": float(row[index["current_cap"]]),
                    "planned_push": planned, "experienced_force": actual, "success_label": success,
                    "time_limit": bool(row[-1]), "events": self.current.pop(int(env), []),
                }
                self.episodes.write(json.dumps(result, separators=(",", ":")) + "\n")
                self.total_episodes += 1
                self.exposed_episodes += actual
        decision = self.course.maybe_update(iteration)
        row = {"iteration": iteration, "caps": self.course.caps.tolist(),
               "finished_episodes": self.total_episodes, "exposed_episodes": self.exposed_episodes,
               "events": self.event_total, "decision": asdict(decision) if decision else None}
        self.updates.write(json.dumps(row, separators=(",", ":")) + "\n")
        return row

    def close(self):
        self.episodes.close()
        self.updates.close()


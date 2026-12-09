"""Fixed experiment schedule and training-evidence writer."""
import json
import math
import threading
from pathlib import Path

import numpy as np

SEED = 9001
TASK = "Go1JoystickFlatTerrain"
ENV_IDS = (0, 113, 241, 379, 503, 631, 761, 887, 1013, 1151, 1277, 1409, 1531, 1657, 1783, 1913)
STAGES = ("start", "01", "05", "10", "25", "50", "75", "end")
WINDOW = 1000
PIN = "124a73fa3303f75a62f8fe04d329b829ed0ebdfb"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def schedule(cfg, length=WINDOW):
    num_envs = cfg["num_envs"]
    batch = cfg["batch_size"] * cfg["num_minibatches"]
    nominal = cfg["num_timesteps"]
    unroll = cfg["unroll_length"]
    if batch != num_envs or cfg["action_repeat"] != 1:
        raise ValueError("Trace requires one unroll per environment per optimizer step")
    update = batch * unroll
    resets = max(cfg["num_resets_per_eval"], 1)
    epochs = max(cfg["num_evals"] - 1, 1) * resets
    epoch_batches = math.ceil(nominal / (epochs * update))
    realized = epoch_batches * epochs * update
    ticks = realized // num_envs
    points = [0, *(math.ceil(nominal * p / (100 * num_envs)) for p in (1, 5, 10, 25, 50, 75)), ticks - length]
    checkpoints = {str(p): math.ceil(nominal * p / (100 * update)) * update for p in (25, 50, 75)}
    checkpoints["100"] = realized
    return dict(seed=SEED, task=TASK, official_pin=PIN, nominal_env_steps=nominal,
                realized_env_steps=realized, environments=num_envs, update_env_steps=update,
                reset_period_ticks=epoch_batches * unroll if cfg["num_resets_per_eval"] else 0,
                checkpoints=checkpoints, environment_ids=list(ENV_IDS),
                windows=[dict(label=label, tick_start=tick, tick_end_exclusive=tick + length,
                              first_global_step_before=tick * num_envs,
                              last_global_step_after=(tick + length) * num_envs)
                         for label, tick in zip(STAGES, points, strict=True)])


class Recorder:
    def __init__(self, output, plan, reward_names, reward_weights):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.plan = plan
        self.reward_names = reward_names
        self.reward_weights = reward_weights
        self.windows = plan["windows"]
        self.pending = {w["label"]: {} for w in self.windows}
        self.completed = set()
        self.lock = threading.Lock()
        write_json(self.output / "window_plan.json", plan)
        write_json(self.output / "rewards.json", dict(names=reward_names, weights=reward_weights))

    def step(self, tick, record):
        tick = int(tick)
        captured = {k: np.array(v) for k, v in record.items()}
        with self.lock:
            matches = [w for w in self.windows if w["tick_start"] <= tick < w["tick_end_exclusive"]]
            if not matches:
                raise RuntimeError(f"Unscheduled training capture {tick}")
            for window in matches:
                self.add_to_window(window, tick, captured)

    def add_to_window(self, window, tick, captured):
        label = window["label"]
        batch = self.pending[label]
        if label in self.completed or tick in batch:
            raise RuntimeError(f"Duplicate training capture {label}/{tick}")
        batch[tick] = captured
        if len(batch) != window["tick_end_exclusive"] - window["tick_start"]:
            return
        ticks = sorted(batch)
        assert ticks == list(range(window["tick_start"], window["tick_end_exclusive"]))
        arrays = {k: np.stack([batch[t][k] for t in ticks]) for k in batch[ticks[0]]}
        nums = np.array(ticks, dtype=np.int64)
        file = self.output / f"training_{label}.npz"
        with file.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, **arrays, tick=nums, env_id=self.plan["environment_ids"],
                                global_step_before=nums * self.plan["environments"],
                                global_step_after=(nums+1) * self.plan["environments"],
                                reward_names=self.reward_names, reward_weights=self.reward_weights)
        file.with_suffix(".tmp").replace(file)
        self.completed.add(label)
        batch.clear()
        print(f"TRAINING_WINDOW {label} {ticks[0]}..{ticks[-1]}", flush=True)

    def finish(self):
        if self.completed != set(self.pending):
            raise RuntimeError(f"Incomplete recorded windows: {self.completed}")

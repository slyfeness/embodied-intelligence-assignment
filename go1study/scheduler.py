"""Global or speed-specific caps with a common versioned frontier sample."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Update:
    seen: list
    successes: list
    rates: list
    previous: list
    current: list
    acted: list
    previous_version: int
    current_version: int


class CapScheduler:
    def __init__(self, params, mode):
        self.params = params
        self.mode = mode
        self.caps = np.full(3, params["maximum"] if mode == "fixed" else params["initial"], np.float32)
        self.counts = np.zeros(3, np.int64)
        self.successes = np.zeros(3, np.int64)
        self.version = 0

    def register(self, speed_bin, success, *, planned, version, amplitude, episode_cap):
        if (not planned or version != self.version or
                amplitude < self.params["frontier_fraction"] * episode_cap):
            return False
        if not np.isclose(episode_cap, self.caps[speed_bin], atol=1e-6):
            raise ValueError("Episode cap differs from the active cap at the same version")
        self.counts[speed_bin] += 1
        self.successes[speed_bin] += int(success)
        return True

    def maybe_update(self, completed_updates):
        if completed_updates % self.params["cadence"]:
            return None
        counts = self.counts.copy()
        successes = self.successes.copy()
        rates = np.divide(successes, counts, out=np.zeros(3), where=counts > 0)
        old = self.caps.copy()
        previous_version = self.version
        acted = self.mode in ("global","speed") and bool((counts >= self.params["min_episodes"]).all())
        if acted:
            feedback=np.repeat(float(rates.mean()),3) if self.mode=="global" else rates
            self.caps[:]=[self.next_cap(c,r) for c,r in zip(old,feedback)]
            self.counts[:] = 0
            self.successes[:] = 0
            self.version += 1
        return Update(counts.tolist(),successes.tolist(),
                      [float(r) if n else None for r,n in zip(rates,counts)],
                      old.tolist(),self.caps.tolist(),[acted]*3,previous_version,self.version)

    def next_cap(self, cap, fraction):
        change = 0
        if fraction >= self.params["raise_threshold"]:
            change = self.params["increment"]
        elif fraction < self.params["lower_threshold"]:
            change = -self.params["increment"]
        return np.clip(cap + change, self.params["minimum"], self.params["maximum"])

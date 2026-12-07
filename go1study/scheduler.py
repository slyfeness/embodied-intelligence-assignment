"""Autonomous contribution: one cap or independent per-speed caps."""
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


class CapScheduler:
    def __init__(self, params, mode):
        self.params = params
        self.mode = mode
        self.caps = np.full(3, params["maximum"] if mode == "fixed" else params["initial"], np.float32)
        self.counts = np.zeros(3, np.int64)
        self.successes = np.zeros(3, np.int64)

    def register(self, speed_bin, success, exposed):
        if exposed:
            self.counts[speed_bin] += 1
            self.successes[speed_bin] += int(success)

    def maybe_update(self, completed_updates):
        if completed_updates % self.params["cadence"]:
            return None
        counts = self.counts.copy()
        successes = self.successes.copy()
        rates = np.divide(successes, counts, out=np.zeros(3), where=counts > 0)
        eligible = counts >= self.params["min_episodes"]
        old = self.caps.copy()
        acted = np.zeros(3, dtype=bool)
        if self.mode == "global" and eligible.all():
            updated = float(rates.mean())
            self.caps[:] = self.next_cap(self.caps[0], updated)
            acted[:] = True
        if self.mode == "speed":
            for slot in np.flatnonzero(eligible):
                self.caps[slot] = self.next_cap(self.caps[slot], rates[slot])
                acted[slot] = True
        self.counts[acted] = 0
        self.successes[acted] = 0
        return Update(counts.tolist(), successes.tolist(),
                      [float(r) if n else None for r, n in zip(rates, counts)],
                      old.tolist(), self.caps.tolist(), acted.tolist())

    def next_cap(self, cap, fraction):
        change = 0
        if fraction >= self.params["raise_threshold"]:
            change = self.params["increment"]
        elif fraction < self.params["lower_threshold"]:
            change = -self.params["increment"]
        return np.clip(cap + change, self.params["minimum"], self.params["maximum"])


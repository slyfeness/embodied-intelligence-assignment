"""Pure checks shared by the V5 calibration and study gates."""
import numpy as np


def amplitudes(mode, level, draws, frontier):
    draws=np.asarray(draws)
    if mode=="fixed":
        return np.full(draws.shape,level,dtype=float)
    if mode=="frontier":
        return level*(frontier+(1-frontier)*draws)
    raise ValueError(mode)


def indices_by_band(bands, n):
    bands=np.asarray(bands)
    indices=[np.flatnonzero(bands==band)[:n] for band in range(3)]
    if any(len(x)!=n for x in indices):
        raise ValueError("Frozen native population had too few initial episodes in at least one band")
    return np.concatenate(indices)


def outcome(steps, horizon, failed, timeout, planned, recovered, start):
    survived=bool(timeout and not failed and steps>=horizon)
    return survived,bool(planned and failed and steps<=start),bool(recovered and survived)


def split_updates(caps, increment):
    return (np.ptp(caps,axis=1)>=increment-2e-6).tolist()


def sampling_update(control_step, episode_steps, steps_per_update):
    """The new episode starts before a course decision made at that control step."""
    started=control_step-episode_steps
    if started<0:
        raise ValueError("Episode starts before the beginning of the rollout")
    return max(0,(started-1)//steps_per_update)

"""Fixed-horizon locomotion and recovery outcomes from one uninterrupted episode."""
import numpy as np

METRIC_FIELDS = (
    "x", "y", "z", "v_x", "v_y", "roll", "pitch", "reward", "action_delta",
    "force_x", "force_y", "force_z", "fall",
)


def first_stable_window(stable, begin, end, length):
    consecutive = 0
    for tick in range(begin, min(end, len(stable))):
        consecutive = consecutive + 1 if stable[tick] else 0
        if consecutive >= length:
            return tick
    return None


def summarize(metrics, cases, settings, scene, dt, *, nonfinite_as_failure=False):
    ev = settings["evaluation"]
    length = metrics.shape[0]
    required = round(ev["stable_window_s"] / dt)
    recovery_horizon = round(ev["recovery_horizon_s"] / dt)
    results = []
    for i, case in enumerate(cases):
        raw = metrics[:, i]
        unsound = ~np.isfinite(raw).all(axis=1)
        stops = np.flatnonzero((raw[:, 12] > 0) | unsound)
        fall = int(stops[0]) if stops.size else None
        numerical=bool(fall is not None and unsound[fall])
        if numerical and not nonfinite_as_failure:
            raise RuntimeError(f"Non-finite simulator output in {scene}, episode {i} before valid termination")
        actual = raw[:fall + (not numerical)] if fall is not None else raw
        n = len(actual)
        error = np.linalg.norm(actual[:, 3:5] - case["command"][:2], axis=1)
        attitude = np.rad2deg(actual[:, 5:7])
        force = actual[:, 9:12]
        penalty = max(ev["post_failure_speed_error"], float(error.max(initial=0)))
        impulse = force.sum(0) * dt
        peak = float(np.linalg.norm(force, axis=-1).max(initial=0))
        exposed = peak > settings["course"]["force_epsilon"]
        scheduled = scene == "S2" and case["a"] > 0
        virtual = scene == "S2" and case["a"] == 0
        onset, end, tick, pre_stable = None, None, None, None
        if scheduled or virtual:
            onset = case["start_step"]
            end = onset + round(case["duration"] / dt) + 1
            stable = (error < ev["stable_velocity_error"]) & (
                np.abs(attitude) < ev["stable_attitude_deg"]).all(1)
            pre_stable = bool(n >= onset and onset >= required and stable[onset-required:onset].all())
            if exposed or virtual:
                tick = first_stable_window(stable, end, end + recovery_horizon, required)
        survived = fall is None
        recovered = bool(tick is not None) if scheduled else None
        stable_virtual = bool(tick is not None) if virtual else None
        track = float(np.exp(-error**2 / .25).sum() / length)
        task_success = bool(survived and track >= ev.get("task_tracking_threshold", .8))
        results.append({
            "episode": case["episode"], "pair_id":case.get("pair_id"),"speed_bin":case["speed_bin"],
            "vx":case["command"][0], "steps":n,
            "survived":survived, "failed":not survived, "task_success":task_success,
            "failed_before_push":bool(scheduled and fall is not None and fall <= onset),
            "success":recovered if scheduled else (stable_virtual if virtual else task_success),
            "scheduled_push":scheduled, "recovered":recovered,
            "recovered_and_survived":bool(recovered and survived) if scheduled else None,
            "pre_push_stable":pre_stable, "virtual_stable":stable_virtual, "actual_exposed":exposed,
            "push_start_tick":onset, "push_end_tick":end, "recovered_tick":tick,
            "push_amplitude_a":case["a"], "direction_y":case.get("direction",[0,0,0])[1],
            "force_peak_n":peak, "impulse_x_ns":float(impulse[0]), "impulse_y_ns":float(impulse[1]),
            "survival_rmse":float(np.sqrt(np.mean(error**2))) if n else None,
            "fixed_horizon_rmse":float(np.sqrt((np.sum(error**2) + (length-n)*penalty**2) / length)),
            "failure_error_penalty":penalty,
            "roll_rms_deg":float(np.sqrt(np.mean(attitude[:,0]**2))) if n else None,
            "pitch_rms_deg":float(np.sqrt(np.mean(attitude[:,1]**2))) if n else None,
            "mean_action_delta":float(actual[:,8].mean()) if n else None, "action_delta_sum":float(actual[:,8].sum()),
            "tracking_reward_full_horizon":track, "mean_step_reward":float(actual[:,7].mean()) if n else None,
            "mean_forward_speed":float(actual[:,3].mean()) if n else None,
        })
        if nonfinite_as_failure:
            results[-1]["numerical_failure_before_valid_end"]=numerical
            results[-1]["first_nonfinite_tick"]=fall if numerical else None
    return results, {name:i for i,name in enumerate(METRIC_FIELDS)}

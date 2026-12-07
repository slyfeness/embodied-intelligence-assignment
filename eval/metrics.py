"""Evaluate the prefailure interval and the full planned horizon separately."""
import numpy as np

from eval.simulation import METRIC_FIELDS


def summarize(metrics, cases, settings, scene, dt):
    ev = settings["evaluation"]
    offsets = {column: i for i, column in enumerate(METRIC_FIELDS)}
    limit = metrics.shape[0]
    results = []
    for i, case in enumerate(cases):
        raw = metrics[:, i]
        unsound = ~np.isfinite(raw).all(axis=1)
        stops = np.flatnonzero((raw[:, offsets["fall"]] > 0) | unsound)
        fall = int(stops[0]) if stops.size else None
        if fall is not None and unsound[fall]:
            raise RuntimeError(f"Non-finite simulator output in {scene} episode {i} before valid termination")
        actual = raw[:fall+1] if fall is not None else raw
        n = len(actual)
        error = np.linalg.norm(actual[:, 3:5] - case["command"][:2], axis=1)
        attitude = np.rad2deg(actual[:, 5:7])
        force = actual[:, 9:12]
        full_error_penalty = max(ev["post_failure_speed_error"], float(error.max()))
        impulse_vec = force.sum(0)*dt
        recovered = None
        actual_exposed = bool(np.linalg.norm(force, axis=-1).max() > settings["course"]["force_epsilon"])
        onset, end, recover_tick = None, None, None
        if scene == "S2":
            onset = case["start_step"]
            end = onset + round(case["duration"]/dt) + 1
            required = round(ev["stable_window_s"]/dt)
            horizon = round(ev["recovery_horizon_s"]/dt)
            stable = (error < ev["stable_velocity_error"]) & (np.abs(attitude) < ev["stable_attitude_deg"]).all(1)
            run = 0
            if actual_exposed:
                for tick in range(end, min(end + horizon, n)):
                    run = run + 1 if stable[tick] else 0
                    if run == required:
                        recover_tick = tick
                        break
            recovered = recover_tick is not None
        track = np.exp(-error**2 / .25).sum()/limit
        success = fall is None
        if scene == "S2":
            success = bool(recovered)
        elif scene in ("S3", "S4"):
            success = bool(success and track >= ev["success_tracking_rough"])
        results.append({
            "episode": i, "speed_bin": case["speed_bin"], "vx": case["command"][0], "steps": n,
            "failed": fall is not None, "failed_before_push": fall is not None and onset is not None and fall <= onset,
            "success": success, "recovered": recovered, "actual_exposed": actual_exposed,
            "push_start_tick": onset, "push_end_tick": end, "recovered_tick": recover_tick,
            "push_amplitude_a": case["a"], "force_peak_n": float(np.linalg.norm(force, axis=-1).max()),
            "impulse_x_ns": float(impulse_vec[0]), "impulse_y_ns": float(impulse_vec[1]),
            "survival_rmse": float(np.sqrt(np.mean(error**2))),
            "fixed_horizon_rmse": float(np.sqrt((np.sum(error**2) + (limit-n)*full_error_penalty**2)/limit)),
            "failure_error_penalty": full_error_penalty,
            "roll_rms_deg": float(np.sqrt(np.mean(attitude[:,0]**2))),
            "pitch_rms_deg": float(np.sqrt(np.mean(attitude[:,1]**2))),
            "mean_action_delta": float(actual[:,8].mean()),
            "action_delta_sum": float(actual[:,8].sum()),
            "tracking_reward_full_horizon": float(track),
            "mean_step_reward": float(actual[:,7].mean()),
        })
    return results, offsets


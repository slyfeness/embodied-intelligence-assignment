"""Validate original evidence and derive time-aligned plots and assay tables."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brax_diagnostics.plan import write_json


ROOT = Path("brax_diagnostics")
OUTPUT = ROOT/"reports"
DATA = ROOT/"data"
TRAIN = DATA/"dev9001"
PHASES = ("25","50","75","100")


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def native_windows(plan):
    output = []
    events = []
    native = TRAIN/"training_windows"
    for window in plan["windows"]:
        label = window["label"]
        with np.load(native/f"training_{label}.npz") as f:
            ticks = f["tick"]
            np.testing.assert_array_equal(ticks, np.arange(window["tick_start"],window["tick_end_exclusive"]))
            np.testing.assert_array_equal(f["env_id"], plan["environment_ids"])
            np.testing.assert_array_equal(f["global_step_before"], ticks*plan["environments"])
            np.testing.assert_array_equal(f["global_step_after"], (ticks+1)*plan["environments"])
            raw = f["reward_raw"]
            env_reward = f["ppo_reward"]
            before_clip = f["reward_before_clip"]
            np.testing.assert_array_equal(env_reward, np.clip(before_clip,0,10000))
            np.testing.assert_allclose(raw@f["reward_weights"],before_clip/.02,atol=5e-5,rtol=1e-4)
            np.testing.assert_allclose(np.tanh(f["action_sample_raw"]),f["action_executed"],atol=4e-7,rtol=2e-6)
            np.testing.assert_array_equal(f["done"],f["real_fall"]|f["timeout"])
            np.testing.assert_array_equal(f["done"],f["discount"]==0)
            np.testing.assert_array_equal(f["actor_command"],f["actor_observation"][:,:,-3:])
            np.testing.assert_array_equal(f["next_actor_command"],f["actor_observation_after"][:,:,-3:])
            change = f["actor_command"] != f["reward_command"]
            end = f["done"]
            feet = f["contacts"]
            same_episode = f["episode_id"][1:] == f["episode_id"][:-1]
            inside_same_block = np.diff(f["official_reset_block"]) == 0
            immediately_after_done = end[:-1] & inside_same_block[:,None]
            changed_command = change[1:].any(axis=-1)
            observed_post_done = int(immediately_after_done.sum())
            post_done_command_diff = int((changed_command & immediately_after_done).sum())
            carried_action = np.any(f["history_before_last_act"][1:]!=0,axis=-1) & immediately_after_done
            events_mask = (feet[1:] != feet[:-1]) & same_episode[:,:,None]
            cmd = f["reward_command"][:,:,0]
            vx = f["local_velocity"][:,:,0]
            std = f["action_exploration_std"]
            row = dict(window=label, tick_first=int(ticks[0]),tick_last=int(ticks[-1]),
                       env_step_first=int(f["global_step_before"][0]),env_step_end=int(f["global_step_after"][-1]),
                       transitions=env_reward.size,falls=int(f["real_fall"].sum()),timeouts=int(f["timeout"].sum()),
                       official_full_reset_boundaries=int(np.count_nonzero(np.diff(f["official_reset_block"]))),
                       mean_step_return=float(env_reward.mean()),zero_reward_share=float((env_reward==0).mean()),
                       negative_preclip_share=float((before_clip<0).mean()),mean_action_std=float(std.mean()),
                       mean_action_abs=float(np.abs(f["action_executed"]).mean()),
                       foot_changes_per_env_second=float(events_mask.sum()/(same_episode.sum()*.02)),
                       cmd_diff_share=float(change.any(axis=-1).mean()),
                       observed_first_ticks_after_done=observed_post_done,
                       first_ticks_after_done_command_diff=post_done_command_diff,
                       first_ticks_after_done_with_retained_action=int(carried_action.sum()),
                       forward_training_rmse=float(np.sqrt(np.square((vx-cmd)[cmd>=.3]).mean())),
                       backward_training_rmse=float(np.sqrt(np.square((vx-cmd)[cmd<=-.3]).mean())))
            row.update({f"weighted_{n}":float(val.mean()*w) for n,val,w in zip(f["reward_names"],np.moveaxis(raw,-1,0),f["reward_weights"],strict=True)})
            output.append(row)
            for i,lane in enumerate(f["env_id"]):
                for eid in np.unique(f["episode_id"][:,i]):
                    sub = (f["episode_id"][:,i]==eid)
                    count = int(sub.sum())
                    tc = ticks[sub]
                    pos = f["displacement_world"][sub,i]
                    move = float(np.abs(vx[sub,i]).mean())
                    segment = dict(window=label,env_id=int(lane),episode_id=int(eid),tick_first=int(tc[0]),tick_last=int(tc[-1]),
                                   controls=count,mean_measured_vx=float(vx[sub,i].mean()),mean_command_vx=float(cmd[sub,i].mean()),
                                   mean_abs_measured_vx=move,mean_reward=float(env_reward[sub,i].mean()),
                                   zero_reward_share=float((env_reward[sub,i]==0).mean()),
                                   mean_action_std=float(std[sub,i].mean()),net_x_world=float(pos[:,0].sum()),
                                   fall=int(f["real_fall"][sub,i].sum()),timeout=int(f["timeout"][sub,i].sum()),
                                   actor_reward_command_differences=int(change[sub,i].any(-1).sum()),
                                   contact_switches=int(np.count_nonzero(feet[sub,i][1:]!=feet[sub,i][:-1])))
                    events.append(segment)
    table(OUTPUT/"training_windows.csv",output)
    table(OUTPUT/"training_episode_segments.csv",events)
    return output,events


def read_motion(plan):
    protocol = json.loads(Path("stage1/configs/protocol.json").read_text())
    gate = protocol["formal_gate"]
    summary = []
    nrows = 0
    for label in PHASES:
        base = DATA/"eval"/label
        receipt = json.loads((base/"receipt.json").read_text())
        assert receipt["checkpoint_sha256"] == sha(TRAIN/"checkpoints"/f"p{label}.params")
        assert receipt["plan_sha256"] == sha(Path("stage1/configs/formal_plan.json"))
        assert receipt["episodes_sha256"] == sha(base/"episodes.csv")
        assert receipt["steps_sha256"] == sha(base/"steps.npz")
        with (base/"episodes.csv").open() as fd:
            rows = list(csv.DictReader(fd))
        cases = json.loads(Path("stage1/configs/formal_plan.json").read_text())["cases"]
        assert len(rows) == len(cases) == 260
        nrows += len(rows)
        for r,ref in zip(rows,cases,strict=True):
            assert (int(r["seed"]),float(r["vx"]),float(r["yaw"])) == (ref["seed"],ref["vx"],ref["yaw"])
        for speed, yaw in protocol["evaluation"]["fixed_cases_vx_yaw"]:
            filtered = [r for r in rows if (float(r["vx"]),float(r["yaw"])) == (speed,yaw)]
            cases = len(filtered)
            assert cases == 20
            avg = lambda field: float(np.mean([float(r[field]) for r in filtered if r[field] != ""]))
            vx = avg("forward_body_mean_ms")
            delta = avg("displacement_initial_heading_m")
            surv = sum(r["survived"] == "True" for r in filtered)
            success = sum(r["success"] == "True" for r in filtered)
            bad = sum(r["stop"] == "NUMERICAL" for r in filtered)
            rmse = avg("rmse_v")
            signed = bool(speed != 0 and vx*speed > 0 and delta*speed > 0)
            direction = "forward" if vx > .01 else "backward" if vx < -.01 else "near_zero"
            summary.append(dict(percent=int(label),env_steps=plan["checkpoints"][label],vx=speed,yaw=yaw,n=cases,
                                survival=surv,success=success,numerical=bad,vx_rmse=rmse,yaw_rmse=avg("rmse_yaw"),
                                actual_vx=vx,direction=direction,displacement_heading=delta,
                                contact_transitions=avg("foot_transitions"), signed=signed,
                                contact_transitions_after_2s=avg("foot_transitions_after_2s"),
                                one_second_walk_windows=avg("one_second_windows_with_two_feet_changing"),
                                straight_gate=bool(speed!=0 and yaw==0 and signed and bad==0 and
                                     surv/cases>=gate["straight_survival_min"] and
                                     success/cases>=gate["straight_joint_success_min"] and rmse<=gate["straight_mean_vx_rmse_max"])))
    table(OUTPUT/"fixed_motion.csv",summary)
    return summary, nrows


def plot(windows, motion, stage_logs):
    x = [m["env_step_first"]/1e6 for m in windows]
    fig, ax = plt.subplots(3,2,figsize=(12.8,8.4),dpi=110,layout="constrained")
    axes = ax.flatten()
    plots = [("mean_step_return","Training sampled mean reward / control"),
             ("zero_reward_share","Training sampled zero reward fraction"),
             ("mean_action_std","Training sampled pre-tanh action std"),
             ("foot_changes_per_env_second","Training contact switches / env-second")]
    for axis,(key,label) in zip(axes,plots):
        axis.plot(x,[v[key] for v in windows],"o-",color="#126660",linewidth=1.6)
        axis.set_title(label)
    if stage_logs:
        official = axes[0].twinx()
        official.plot(*zip(*stage_logs,strict=True),color="#b34f26",alpha=.65,marker=".",linestyle=":")
        official.set_ylabel("Official internal eval return",color="#b34f26")
    for i,case in enumerate((-.8,.8)):
        rows = [r for r in motion if r["vx"]==case and r["yaw"]==0]
        x_eval = [r["env_steps"]/1e6 for r in rows]
        axes[4].plot(x_eval,[r["vx_rmse"] for r in rows],".-",label=f"{case:+.1f} m/s",color=("#a9502c","#2962a3")[i])
        axes[5].plot(x_eval,[r["actual_vx"] for r in rows],".-",label=f"{case:+.1f} m/s",color=("#a9502c","#2962a3")[i])
        axes[5].axhline(case,color=("#a9502c","#2962a3")[i],linestyle=":",alpha=.6)
    axes[4].set_title("Frozen assay vx RMSE (includes fall penalty)")
    axes[5].set_title("Frozen assay measured mean body vx")
    for axis in axes:
        axis.set_xlabel("Global environment steps (millions)")
        axis.set_xlim(-3,max(x)+12)
        axis.grid(True,alpha=.2)
    for axis in axes[4:]:
        axis.legend()
    fig.suptitle("Go1 native Brax PPO: training interaction windows and fixed checkpoint assays")
    fig.savefig(OUTPUT/"training_timeline.png")
    plt.close(fig)


def verify_final_native(plan):
    import jax
    from brax.io import model
    from brax.training.agents.ppo import checkpoint
    step = plan["checkpoints"]["100"]
    official = list((TRAIN/"official").glob(f"*/checkpoints/{step:012d}"))
    assert len(official) == 1, official
    a = tuple(checkpoint.load(official[0].resolve()))
    b = tuple(model.load_params(TRAIN/"checkpoints"/"p100.params"))
    leaves_a, tree_a = jax.tree.flatten(a)
    leaves_b, tree_b = jax.tree.flatten(b)
    assert tree_a == tree_b, (tree_a, tree_b)
    for x,y in zip(leaves_a,leaves_b,strict=True):
        np.testing.assert_array_equal(x,y)
    return len(leaves_a)


def main():
    import re
    OUTPUT.mkdir(exist_ok=True)
    plan = json.loads((TRAIN/"effective_plan.json").read_text())
    native_leaves = verify_final_native(plan)
    windows, segments = native_windows(plan)
    motion, eval_rows = read_motion(plan)
    stage_logs = []
    logpath = Path((ROOT/"control"/"active_log").read_text().strip())
    for line in logpath.read_text().splitlines():
        match = re.fullmatch(r"(\d+): reward=(-?\d+\.\d+)",line)
        if match:
            stage_logs.append((int(match.group(1))/1e6,float(match.group(2))))
    plot(windows,motion,stage_logs)
    write_json(OUTPUT/"integrity_eval.json",dict(windows=len(windows),training_samples=sum(row["transitions"] for row in windows),
        checkpoints=len(PHASES), native_final_parameter_leaves_equal=native_leaves, frozen_assay_episodes=eval_rows, historical_release="go1-native-baseline-stage1-20261209",
        historical_main_table="stage1/reports/M6_ACCEPTANCE.md", official_internal_log_points=len(stage_logs),
        trace_episode_segments=len(segments)))


if __name__ == "__main__":
    main()

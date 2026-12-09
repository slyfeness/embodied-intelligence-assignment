"""Use the pinned upstream RSL-RL runner, its config and its JAX/Torch bridge."""
import argparse
from functools import partial
import json
import os
import random
import time

import jax
from jax import numpy as jnp
import numpy as np
import torch
import warp

from learning.train_rsl_rl import get_rl_config
from mujoco_playground import registry
from mujoco_playground._src.wrapper_torch import RSLRLBraxWrapper, _jax_to_torch
from rsl_rl.runners import OnPolicyRunner

from go1study.environment import CourseJoystick
from go1study.ledger import EpisodeLedger
from go1study.project import ROOT, config, digest, load_json, write_json
from go1study.scheduler import CapScheduler


class StudyBridge(RSLRLBraxWrapper):
    """Extend the native bridge only to collect traces and inject per-iteration caps."""
    def __init__(self, raw, envs, seed, ledger, steps, **kwargs):
        self.reset_seconds = []
        self.first_step_seconds = None
        self.pending = []
        self.cfg = raw._config.to_dict()
        self.ledger = ledger
        self.steps_per_update = steps
        super().__init__(raw, envs, seed, raw._config.episode_length, 1, **kwargs)
        self.step_fn = jax.jit(partial(raw.batched_step, self.env))

    def reset(self):
        tick = time.perf_counter()
        obs = super().reset()
        jax.block_until_ready(self.env_state.obs["state"])
        self.reset_seconds.append(time.perf_counter() - tick)
        return obs

    def step(self, action):
        start = time.perf_counter()
        obs, reward, done, info = super().step(action)
        if self.first_step_seconds is None:
            self.first_step_seconds = time.perf_counter() - start
        packet = _jax_to_torch(self.env_state.info["study_packet"])
        self.pending.append(torch.cat((packet, done.reshape(-1, 1), info["time_outs"].reshape(-1, 1)), dim=1))
        return obs, reward, done, info

    def complete_update(self, iteration):
        if len(self.pending) != self.steps_per_update:
            raise RuntimeError(f"Unexpected rollout length at update {iteration}")
        rows = torch.stack(self.pending).cpu().numpy()
        self.pending.clear()
        previous_version = self.ledger.course.version
        row = self.ledger.consume(rows, iteration)
        if previous_version != self.ledger.course.version:
            caps = jnp.asarray(self.ledger.course.caps)
            self.env_state.info["study_caps"] = jnp.broadcast_to(caps, (self.num_envs, 3))
            self.env_state.info["study_version"] = jnp.full((self.num_envs,), self.ledger.course.version, jnp.int32)
        return row


class TimedRunner(OnPolicyRunner):
    def __init__(self, *args, **kwargs):
        self.checkpoint_seconds = []
        super().__init__(*args, **kwargs)

    def save(self, path, infos=None):
        tick = time.perf_counter()
        super().save(path, infos=infos)
        self.checkpoint_seconds.append(time.perf_counter() - tick)


VARIANTS = {
    "original":{"tracking_lin_vel":1.0,"pose":.5},
    "track2":{"tracking_lin_vel":2.0,"pose":.5},
    "track2_pose025":{"tracking_lin_vel":2.0,"pose":.25},
    "track2_pose025_signed":{"tracking_lin_vel":2.0,"pose":.25,"signed_reward":True},
    "track2_base750":{"tracking_lin_vel":2.0,"pose":.5,"base_updates":750},
    "track2_base750_half_lr":{"tracking_lin_vel":2.0,"pose":.5,"base_updates":750,"base_learning_rate":.00015},
    "track2_base850_half_lr":{"tracking_lin_vel":2.0,"pose":.5,"base_updates":850,"base_learning_rate":.00015},
}


def args_for():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["BASE", "B0", "B1", "B2", "B3"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--v4", action="store_true")
    parser.add_argument("--v5", action="store_true")
    parser.add_argument("--v6", action="store_true")
    parser.add_argument("--phase", choices=["dev","base","push"],required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS),default="original")
    return parser.parse_args()


def main():
    args = args_for()
    begin = time.perf_counter()
    settings = config()
    spec = load_json(ROOT/"configs/v2.json")
    if args.v4:
        assert args.phase=="base" and not args.smoke
        assert load_json(ROOT/"results/v4_stable.json")["passed"]
        spec["formal_seeds"]=load_json(ROOT/"results/v4_seed_lock.json")["used"]
    if args.v5:
        assert not args.v4 and args.phase=="base" and not args.smoke
        assert load_json(ROOT/"results/v5_mechanism_gate.json")["passed"]
        spec["formal_seeds"]=load_json(ROOT/"results/v5_seed_lock.json")["used"]
    if args.v6:
        assert not (args.v4 or args.v5 or args.smoke) and args.phase=="base"
        assert load_json(ROOT/"results/v6_mechanism_gate.json")["passed"]
        spec["formal_seeds"]=load_json(ROOT/"results/v6_seed_lock.json")["used"]
    options = settings["training"]
    settings["course"].update(spec["course"])
    if args.smoke:
        env_count, update_count, steps = (1024, 60, 24) if args.phase=="push" else (128,8,24)
        folder=ROOT/"logs/smoke_v2"/args.phase/args.group/str(args.seed)
        budget={"environments":env_count,"updates":update_count,"steps_per_update":steps}
        weights=VARIANTS[args.variant]
    elif args.phase=="dev":
        assert args.seed in spec["development_seeds"] and args.group=="BASE"
        weights=VARIANTS[args.variant]
        budget=dict(spec["training"],updates=weights.get("base_updates",spec["training"]["updates"]))
        env_count, update_count, steps = (budget[x] for x in ("environments","updates","steps_per_update"))
        folder=ROOT/"logs/dev"/args.variant/str(args.seed)
    else:
        assert args.seed in spec["formal_seeds"]
        frozen=load_json(ROOT/"configs/v2_training_frozen.json")
        assert frozen["v2_spec_sha256"]==digest(ROOT/"configs/v2.json")
        budget=frozen.get("base_budget",frozen["budget"]) if args.phase=="base" else frozen["budget"]
        env_count, update_count, steps = (budget[x] for x in ("environments","updates","steps_per_update"))
        weights=frozen["weights"]
        if args.phase=="base":
            assert args.group=="BASE"
            folder=ROOT/"logs/base"/str(args.seed)
        else:
            assert args.group in settings["groups"]
            folder=ROOT/"logs/push"/args.group/str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"receipt.json").exists():
        print(f"Already finished {folder}")
        return
    if (folder/"configuration.json").exists():
        raise RuntimeError(f"Incomplete run exists: {folder}")
    if torch.cuda.device_count() != 1 or len(jax.devices("gpu")) != 1:
        raise RuntimeError("Each policy process must see exactly one CUDA device")
    print("Devices", jax.devices("gpu"), torch.cuda.get_device_name(0), flush=True)
    effective_seed=args.seed+spec["stage2_rng_offset"] if args.phase=="push" else args.seed
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    torch.set_num_threads(2)
    warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    study = CourseJoystick(settings,args.group,update_count,steps,env_count,args.phase,weights)
    scheduler = CapScheduler(settings["course"],settings["groups"].get(args.group,{"caps":"off"})["caps"])
    ledger = EpisodeLedger(folder,scheduler,study._config.episode_length,study.dt)
    bridge = StudyBridge(study,env_count,effective_seed,ledger,steps,device_rank=0,
                         randomization_fn=registry.get_domain_randomizer(settings["task"]))
    rl = get_rl_config(settings["task"])
    if args.phase!="push" and "base_learning_rate" in weights:
        rl.algorithm.learning_rate=weights["base_learning_rate"]
    rl.obs_groups = {"policy": ["state"], "critic": ["privileged_state"]}
    rl.seed = effective_seed
    rl.logger = "tensorboard"
    rl.run_name = f"{args.group}-{args.seed}"
    rl.num_steps_per_env = steps
    rl.max_iterations = update_count
    rl.save_interval = options["checkpoint_interval"]
    train_cfg = rl.to_dict()
    write_json(folder / "configuration.json", {
        "args":vars(args), "budget":budget, "seed_runtime":effective_seed, "reward_weights":weights, "environment": study._config.to_dict(), "rsl_rl": train_cfg,
        "device_mask": os.environ.get("CUDA_VISIBLE_DEVICES"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_step": os.environ.get("SLURM_STEP_ID"), "project_config_sha256": digest(ROOT / "configs/study.json"),
    })
    runner = TimedRunner(bridge, train_cfg, log_dir=str(folder), device="cuda:0")
    if args.v4 or args.v5 or args.v6:
        from tools.v4_protocol import optimizer_receipt
        params=optimizer_receipt(weights["base_learning_rate"],
                                 [float(p["lr"]) for p in runner.alg.optimizer.param_groups],runner.alg.learning_rate)
        assert not runner.alg.optimizer.state
        actual=load_json(folder/"configuration.json")
        write_json(folder/"effective_configuration.json",actual|{"optimizer_param_groups_lr":params,
                   "phase":("V6" if args.v6 else "V5" if args.v5 else "V4")+" formal base",
                   "stable_receipt_sha256":digest(ROOT/("source/v4/results/v4_stable.json" if args.v5 or args.v6 else "results/v4_stable.json"))})
    initial = None
    if args.phase=="push":
        base=ROOT/"logs/base"/str(args.seed) if not args.smoke else ROOT/"logs/smoke_v2/base/BASE"/str(args.seed)
        source=base/"final.pt"
        base_sha=digest(source)
        assert base_sha==load_json(base/"receipt.json")["checkpoint_sha256"]
        if not args.smoke:
            gate=load_json(ROOT/"results/base_gate.json")
            assert gate["all_passed"] and gate["checkpoint_sha256"][str(args.seed)]==base_sha
        snapshot=torch.load(source,map_location="cpu",weights_only=False)
        runner.alg.policy.load_state_dict(snapshot["model_state_dict"],strict=True)
        actual=runner.alg.policy.state_dict()
        assert all(torch.equal(value.cpu(),snapshot["model_state_dict"][name]) for name,value in actual.items())
        assert not runner.alg.optimizer.state
        initial={"checkpoint_sha256":base_sha,"seed":args.seed,"optimizer":"fresh Adam",
                 "state_keys_verified":len(actual),"observation_normalization_included":True}
        write_json(folder/"initialization.json",initial)
    status = []
    native_log = runner.logger.log
    with (folder / "iteration_times.jsonl").open("w", buffering=1) as log:
        def measure(**kwargs):
            completed = kwargs["it"] + 1
            result = bridge.complete_update(completed)
            item = {"update": completed, "collection_seconds": kwargs["collect_time"],
                    "learning_seconds": kwargs["learn_time"], **result}
            for k, value in kwargs["loss_dict"].items():
                item[k] = float(value)
                if not np.isfinite(item[k]):
                    if args.v5 or args.v6:
                        write_json(folder/"numerical_anomaly.json",{"update":completed,"nonfinite_loss":k,
                                   "stage":"formal_base"})
                    raise FloatingPointError(f"{k} failed at update {completed}")
            log.write(json.dumps(item) + "\n")
            status.append(item)
            native_log(**kwargs)
        runner.logger.log = measure
        try:
            runner.learn(num_learning_iterations=update_count, init_at_random_ep_len=False)
        finally:
            ledger.close()
    if len(status) != update_count:
        raise RuntimeError("The experiment did not execute the frozen budget")
    source = folder / f"model_{update_count-1}.pt"
    final = folder / "final.pt"
    source.replace(final)
    state = torch.load(final, map_location="cpu", weights_only=False)
    norm = [name for name in state["model_state_dict"] if "obs_normalizer" in name]
    assert any(name.startswith("actor_obs_normalizer.") for name in norm)
    assert any(name.startswith("critic_obs_normalizer.") for name in norm)
    if bridge.num_obs != (48,) and bridge.num_obs != 48:
        raise RuntimeError(f"Unexpected actor observation shape {bridge.num_obs}")
    wall = time.perf_counter() - begin
    actual_steps = env_count * steps * update_count
    steady = status[1:] or status
    measured = sum(r["collection_seconds"] + r["learning_seconds"] for r in steady)
    write_json(folder / "receipt.json", {
        "group": args.group, "seed": args.seed, "phase": args.phase, "smoke": args.smoke, "init":initial,
        "envs": env_count, "updates": update_count, "rollout_steps":steps, "environment_steps": actual_steps,
        "actor_obs": bridge.num_obs, "critic_obs": bridge.num_privileged_obs, "actions": bridge.num_actions,
        "rendered_backend": settings["sim_impl"], "completed_episodes": ledger.total_episodes,
        "exposed_episodes": ledger.exposed_episodes, "perturbation_events": ledger.event_total,
        "first_step_seconds": bridge.first_step_seconds, "reset_seconds": bridge.reset_seconds,
        "steady_steps_per_second": (env_count * steps * len(steady)) / measured,
        "steady_training_seconds": measured, "wall_seconds": wall, "effective_steps_per_second": actual_steps / wall,
        "checkpoint_write_seconds": sum(runner.checkpoint_seconds), "checkpoint_sha256": digest(final),
        "checkpoint": str(final), "normalization_state": norm, "final_caps": scheduler.caps.tolist(),
        "joints": [study.mj_model.joint(i).name for i in range(1, study.mj_model.njnt)],
        "default_pose": np.asarray(study._default_pose).tolist(),
    })


if __name__ == "__main__":
    main()


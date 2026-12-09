"""Run the pre-existing frozen Go1 motion assay with a native Brax checkpoint."""
import argparse
import csv
import json
from pathlib import Path

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
import jax
import jax.numpy as jp
import numpy as np

from brax_diagnostics.plan import write_json
from eval.run import summarize
from stage1.diagnose import Recorder, make_video
from train.run import sha

FIELDS = ("qpos","qvel","ctrl","local","world","rpy","contacts","raw_rewards","command")


def evaluate(label, location):
    parent = location / "dev9001"
    out = location / "eval" / label
    out.mkdir(parents=True, exist_ok=False)
    weights = parent / "checkpoints" / f"p{label}.params"
    runtime = json.loads((parent / "runtime.json").read_text())
    plan_path = Path("stage1/configs/formal_plan.json")
    plan = json.loads(plan_path.read_text())
    assert sha(Path("stage1/configs/protocol.json")) == plan["protocol_sha256"]
    assert sha(Path("stage1/configs/native_runtime.json")) == plan["native_runtime_sha256"]
    cases = plan["cases"]
    options = json.loads(Path("configs/frozen.json").read_text())["evaluation"]
    sim = Recorder("straight", options, len(cases), "jax")
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray([r["seed"] for r in cases], dtype=jp.uint32))
    cmds = jp.asarray([[r["vx"], r["vy"], r["yaw"]] for r in cases], dtype=jp.float32)
    initial = jax.jit(jax.vmap(sim.reset_case))(keys, cmds, jp.zeros(len(cases)), jp.ones(len(cases)))
    initial_pos = np.asarray(initial.data.qpos)
    sizes = {k:v.shape[1:] for k,v in initial.obs.items()}
    params = model.load_params(weights)
    net = networks.make_ppo_networks(sizes, sim.action_size, running_statistics.normalize,
                                     **runtime["official_recipe"]["network_factory"])
    inference = networks.make_inference_fn(net)(params, deterministic=True)

    def step(state, _):
        obs = state.obs["state"]
        action, _ = inference(state.obs, jax.random.PRNGKey(9001))
        after, packet, physical = jax.vmap(sim.tick)(state, action)
        return after, (packet, physical, obs, action)

    def collect(state):
        return jax.lax.scan(step, state, None, length=1000)[1]

    packet, native, obs, action = jax.device_get(jax.jit(collect)(initial))
    rows = summarize(packet,cases,"straight",options)
    arrays = dict(zip(FIELDS, native, strict=True))
    arrays["actor_observation"] = obs
    arrays["action_executed"] = action
    arrays["valid"] = np.arange(1000)[:,None] < np.asarray([r["steps"] for r in rows])[None,:]
    arrays["displacement_world"] = arrays["qpos"][:,:,:3] - initial_pos[None,:,:3]
    q = initial_pos[:,3:7]
    heading = np.stack((1-2*(q[:,2]**2+q[:,3]**2), 2*(q[:,1]*q[:,2]+q[:,0]*q[:,3])),axis=-1)
    displacement = np.sum(arrays["displacement_world"][:,:,:2] * heading[None,:,:],axis=-1)
    arrays["displacement_heading"] = displacement
    scales = sim._config.reward_config.scales.to_dict()
    names = sorted(scales)
    weighted = arrays["raw_rewards"] * np.asarray([scales[k] for k in names],np.float32)
    np.testing.assert_allclose(np.clip(.02*weighted.sum(axis=-1),0,10000)[arrays["valid"]],
                               packet[:,:,5][arrays["valid"]], rtol=3e-5, atol=2e-6)
    np.testing.assert_array_equal(obs[..., -3:][arrays["valid"]], arrays["command"][arrays["valid"]])
    initial_contact = np.asarray(jax.vmap(sim.snapshot)(initial)[6])
    for i,row in enumerate(rows):
        n = int(row["steps"])
        contact = np.vstack([initial_contact[i], arrays["contacts"][:n,i]])
        differences = contact[1:] != contact[:-1]
        change = np.count_nonzero(differences,axis=0)
        steady = differences[100:]
        continuous_windows = sum(bool(np.any(steady[k:k+50],axis=0).sum()>=2)
                                 for k in range(0,len(steady)-49,50))
        row.update(survived=row["stop"]=="HORIZON", forward_body_mean_ms=float(arrays["local"][:n,i,0].mean()) if n else None,
                   forward_world_x_mean_ms=float(arrays["world"][:n,i,0].mean()) if n else None,
                   displacement_initial_heading_m=float(displacement[n-1,i]) if n else None,
                   displacement_world_x_m=float(arrays["displacement_world"][n-1,i,0]) if n else None,
                   foot_transitions=int(change.sum()), foot_transitions_by_index=" ".join(map(str,change)),
                   foot_transitions_after_2s=int(steady.sum()),
                   one_second_windows_with_two_feet_changing=continuous_windows)
    with (out/"episodes.csv").open("w",newline="") as fd:
        writer = csv.DictWriter(fd,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"steps.npz", **arrays, initial_qpos=initial_pos, initial_contact=initial_contact,
                        case_seeds=np.asarray([r["seed"] for r in rows]), reward_names=np.asarray(names),
                        reward_weights=[scales[k] for k in names], summary_packet=packet)

    video = []
    if label == "100":
        for vx in (.8,-.8):
            group = [i for i,row in enumerate(rows) if (row["vx"],row["yaw"]) == (vx,0.0)]
            middle = float(np.median([rows[i]["rmse_v"] for i in group]))
            selected = min(group, key=lambda i:(abs(rows[i]["rmse_v"]-middle), rows[i]["seed"]))
            row = rows[selected]
            name = f"vx_{vx:+.1f}_seed_{row['seed']}.mp4"
            if row["steps"] > 0:
                make_video(sim, arrays, selected, row, out/name)
                video.append(dict(file=name, case_index=selected, seed=row["seed"], vx=vx, steps=row["steps"],
                                  selection="Nearest to median vx RMSE, ties to smallest seed"))
    write_json(out/"receipt.json",dict(percentage=label, cases=len(rows), checkpoint_sha256=sha(weights),
               plan_sha256=sha(plan_path), episodes_sha256=sha(out/"episodes.csv"),
               steps_sha256=sha(out/"steps.npz"), videos=video,
               passed=sum(r["success"] for r in rows), backend=sim.mjx_model.impl.value))
    print(f"ASSAY {label} {len(rows)} cases, {sum(r['success'] for r in rows)} passed",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("percentage",choices=("25","50","75","100"))
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    evaluate(args.percentage, args.root)

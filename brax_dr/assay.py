"""Run the pre-existing frozen Go1 motion assay with a native Brax checkpoint."""
import argparse
import csv
import json
from pathlib import Path

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import cv2
import jax
import jax.numpy as jp
import numpy as np

from brax_diagnostics.plan import write_json
from eval.run import summarize
from stage1.diagnose import Recorder, make_video
from train.run import sha

FIELDS = ("qpos","qvel","ctrl","local","world","rpy","contacts","raw_rewards","command")


def verify_load(inference, params, parent, training, shapes, action_size):
    final = training["actual_env_steps"]
    native = list((parent/"official").glob(f"*/checkpoints/{final:012d}"))
    assert len(native)==1, native
    original = tuple(checkpoint.load(native[0].resolve()))
    a,shape_a=jax.tree.flatten(original)
    b,shape_b=jax.tree.flatten(tuple(params))
    assert shape_a==shape_b
    for x,y in zip(a,b,strict=True):
        np.testing.assert_array_equal(x,y)
        assert np.isfinite(x).all()
    with np.load(parent/"inference_probe.npz") as probe:
        obs={k:jp.asarray(probe[k]) for k in ("state","privileged_state")}
        replay=jax.jit(inference)(obs,jax.random.PRNGKey(0))[0]
        np.testing.assert_array_equal(replay,probe["actions"])
        assert np.isfinite(replay).all() and np.max(np.abs(replay))<=1.0
        return dict(status="LOADED",checkpoint_leaves_equal=len(a),
            observation_shapes={k:list(v) for k,v in shapes.items()},action_space=[-1.,1.],action_size=action_size,
            probe_count=len(replay),exact_deterministic_actions=True)


def render_keyframes(video):
    stream=cv2.VideoCapture(str(video))
    try:
        count=int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        assert count>0
        tiles=[]
        for fraction in (.2,.4,.6,.8):
            stream.set(cv2.CAP_PROP_POS_FRAMES, int((count-1)*fraction))
            ok,frame=stream.read()
            assert ok
            tiles.append(cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA))
        grid=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
        assert cv2.imwrite(str(video.with_suffix(".png")),grid)
    finally:
        stream.release()


def evaluate(seed,label, location):
    parent = location / f"seed_{seed}"
    out = parent / "eval" / label
    out.mkdir(parents=True, exist_ok=False)
    weights = parent / "checkpoints" / f"p{label}.params"
    runtime = json.loads((parent / "runtime.json").read_text())
    plan_path = Path("stage1/configs/formal_plan.json")
    plan = json.loads(plan_path.read_text())
    training = json.loads((parent/"TRAINING_COMPLETE.json").read_text())
    assert sha(plan_path)==training["formal_plan_sha256"]
    assert sha(weights)==training["actual_checkpoints_sha256"][label]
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
    if label=="100":
        proof = verify_load(inference, params, parent, training, sizes, sim.action_size)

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
                   yaw_mean_rad_s=float(packet[:n,i,2].mean()) if n else None,
                   displacement_initial_heading_m=float(displacement[n-1,i]) if n else None,
                   displacement_world_x_m=float(arrays["displacement_world"][n-1,i,0]) if n else None,
                   foot_transitions=int(change.sum()), foot_transitions_by_index=" ".join(map(str,change)),
                   foot_transitions_after_2s=int(steady.sum()),
                   one_second_windows_with_two_feet_changing=continuous_windows)
    with (out/"episodes.csv").open("w",newline="") as fd:
        writer = csv.DictWriter(fd,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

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
                render_keyframes(out/name)
                n=int(row["steps"])
                np.savez_compressed(out/name.replace(".mp4",".npz"),
                    **{k:a[:n,selected] for k,a in arrays.items()}, initial_qpos=initial_pos[selected],
                    reward_names=np.asarray(names),reward_weights=[scales[k] for k in names])
                video.append(dict(file=name, case_index=selected, seed=row["seed"], vx=vx, steps=row["steps"],
                                  selection="Nearest to median vx RMSE, ties to smallest seed"))
    if label=="100":
        full = [i for i,r in enumerate(rows) if r["steps"]==1000 and (r["vx"],r["yaw"]) == (.8,0.)]
        proof["complete_replay"] = bool(full)
        if full:
            i = full[0]
            proof.update(case_index=i,case_seed=rows[i]["seed"],controls=rows[i]["steps"],
                         success=rows[i]["success"],all_actions_finite=bool(np.isfinite(action[:,i]).all()))
        else:
            proof["status"]="INCOMPLETE_1000_CONTROL_REPLAY"
        write_json(out/"INDEPENDENT_LOAD.json",proof)
    write_json(out/"receipt.json",dict(percentage=label, seed=seed, cases=len(rows), checkpoint_sha256=sha(weights),
               plan_sha256=sha(plan_path), episodes_sha256=sha(out/"episodes.csv"),
               videos=video, nominal_physics=True, noise=sim._config.noise_config.to_dict(),
               passed=sum(r["success"] for r in rows), backend=sim.mjx_model.impl.value))
    print(f"ASSAY {seed}/{label}: {len(rows)} cases, {sum(r['success'] for r in rows)} passed",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int,choices=(9001,101,202,303))
    parser.add_argument("percentage",choices=("25","50","75","100"))
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    evaluate(args.seed,args.percentage, args.root)

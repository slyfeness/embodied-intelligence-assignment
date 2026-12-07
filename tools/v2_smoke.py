"""Exercise native force and terminal-packet retention on an allocated GPU."""
from functools import partial
from pathlib import Path
import tempfile

import jax
from jax import numpy as jnp, random
import numpy as np
import torch
from mujoco_playground import registry

from go1study.environment import CourseJoystick,PACKET_COLUMNS
from go1study.ledger import EpisodeLedger
from go1study.project import ROOT,config,load_json,write_json
from go1study.scheduler import CapScheduler
from go1study.training import StudyBridge,VARIANTS


def main():
    settings=config()
    spec=load_json(ROOT/"configs/v2.json")
    settings["course"].update(spec["course"],push_episode_probability=1.)
    raw=CourseJoystick(settings,"B2",60,24,4,"push",VARIANTS["original"])
    rng=random.PRNGKey(248)
    snapshot=raw.reset(rng)
    small=snapshot.replace(info=dict(snapshot.info, study_caps=jnp.full(3,.6)))
    large=snapshot.replace(info=dict(snapshot.info, study_caps=jnp.full(3,1.2),study_version=jnp.int32(1)))
    set_episode=jax.jit(raw._start_bits)
    info1,_=set_episode(small.info,small.obs)
    info2,_=set_episode(large.info,large.obs)
    assert float(info1["pert_mag"])>0 and float(info1["pert_mag"])*2==float(info2["pert_mag"])
    assert int(info1["study_episode_version"])==0 and int(info2["study_episode_version"])==1
    def midway(info):
        return snapshot.replace(info=dict(info,study_elapsed=info["steps_until_next_pert"]+2))
    kick=jax.jit(raw._maybe_apply_perturbation)
    f1=np.asarray(kick(midway(info1)).data.xfrc_applied[raw._torso_body_id,:3])
    f2=np.asarray(kick(midway(info2)).data.xfrc_applied[raw._torso_body_id,:3])
    assert np.linalg.norm(f1)>0
    np.testing.assert_allclose(f2,2*f1,rtol=1e-6,atol=1e-7)
    with tempfile.TemporaryDirectory(dir=ROOT/"cache/tmp") as work:
        ledger=EpisodeLedger(Path(work),CapScheduler(settings["course"],"speed"),raw._config.episode_length,raw.dt)
        env=StudyBridge(raw,4,39,ledger,1,device_rank=0,
                        randomization_fn=registry.get_domain_randomizer(settings["task"]))
        env.reset()
        # The first step will hit the real wrapper timeout. Verify the outgoing
        # packet is retained even though the next episode has already begun.
        n=raw._config.episode_length
        old_versions=env.env_state.info["study_episode_version"]
        env.env_state.info["study_version"]=jnp.full((4,),3,jnp.int32)
        env.env_state.info["study_elapsed"]=jnp.full((4,),n-1,jnp.int32)
        env.env_state.info["steps"]=jnp.full((4,),n-1,jnp.int32)
        _,_,done,_=env.step(torch.zeros(4,12,device="cuda:0"))
        assert bool(done.all())
        packet=np.asarray(env.env_state.info["study_packet"])
        n_col=PACKET_COLUMNS.index("episode_step")
        v_col=PACKET_COLUMNS.index("episode_version")
        np.testing.assert_array_equal(packet[:,n_col],np.full(4,n))
        np.testing.assert_array_equal(packet[:,v_col],np.asarray(old_versions))
        np.testing.assert_array_equal(np.asarray(env.env_state.info["study_elapsed"]),np.zeros(4))
        np.testing.assert_array_equal(np.asarray(env.env_state.info["study_episode_version"]),np.full(4,3))
        ledger.close()
    write_json(ROOT/"results/v2_gpu_regression.json",{"native_force_ratio":float(np.linalg.norm(f2)/np.linalg.norm(f1)),
        "force_N_for_two_caps":[f1.tolist(),f2.tolist()],"terminal_cases":4,"terminal_episode_step":n,
        "terminal_version":0,"new_episode_version":3})
    print("Native force and automatic reset regression passed",flush=True)


if __name__=="__main__":
    main()

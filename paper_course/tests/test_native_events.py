"""Verify score attribution and isolation on the pinned native Go1 transition."""
import json
from pathlib import Path
import tempfile

import jax
import jax.numpy as jp
from mujoco_playground import registry
import numpy as np

from brax_diagnostics.plan import TASK
from paper_course.curriculum import Curriculum
from paper_course.integration import patch_environment

def main():
    config=json.loads(Path("paper_course/configs/frozen.json").read_text())
    course=Curriculum(config,"G")
    with tempfile.TemporaryDirectory(dir="paper_course/data") as tmp:
        patch_environment(course,Path(tmp))
        native=lambda:registry.load(TASK,config_overrides={"impl":"jax"})
        env=native()
        env._paper_training=True
        supply=course.initial().weights.at[:].set(0).at[0].set(1)
        old_bin=5*12+6
        old_cmd=jp.array([-.2,.1,.3],dtype=jp.float32)
        jnpkey=jax.random.PRNGKey(9001)
        reset=jax.jit(env.reset)
        advance=jax.jit(env.step)
        for timeout in (False,True):
            original=reset(jnpkey)
            original.info.update(command=old_cmd,steps_until_next_cmd=jp.int32(1),
                pc_cdf=course.cdf(supply),pc_bin=jp.int32(old_bin),pc_steps=jp.int32(49),
                pc_score=jp.full(2,49.,jp.float32),steps=jp.int32(999 if timeout else 49))
            result=advance(original,jp.zeros(12,jp.float32))
            assert not bool(result.done)
            assert int(result.info["pc_used_bin"])==old_bin
            assert int(result.info["pc_old_bin"])==old_bin
            assert int(result.info["pc_bin"])==0
            assert bool(result.info["pc_apply"]) is not timeout
            assert bool(result.info["pc_exclude"]) is timeout
            assert np.all(np.asarray(result.info["pc_good"])==np.array([not timeout,not timeout]))
            np.testing.assert_allclose(result.obs["state"][45:48],old_cmd,rtol=0,atol=0)
            assert np.all(np.asarray(result.info["command"])[[0,2]] < -2.5)
        eval_env=native()
        evaluation=jax.jit(eval_env.reset)(jnpkey)
        after=jax.jit(eval_env.step)(evaluation,jp.zeros(12,jp.float32))
        assert not any(k.startswith("pc_") for k in after.info)
        print("NATIVE_EVENT_ATTRIBUTION_AND_EVALUATION_ISOLATION_PASS",flush=True)


if __name__=="__main__":
    main()

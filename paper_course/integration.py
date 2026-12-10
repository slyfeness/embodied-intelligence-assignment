"""Preserve native reset, sensing, rewards and PPO. Attach course data to native transitions."""
import functools
from pathlib import Path

import jax
import jax.numpy as jp
from mujoco_playground._src import locomotion
from mujoco_playground._src.locomotion.go1 import joystick

from brax_diagnostics.instrument import compile_source, once


EXTRAS=("pc_old_bin","pc_good","pc_apply","pc_exclude","pc_used_bin","pc_mismatch")


def patch_environment(course,patch_dir):
    old=joystick.Joystick
    cdf_shape=course.cdf(course.initial().weights).shape
    def init(info):
        info.update(pc_cdf=jp.zeros(cdf_shape,jp.float32),pc_fresh=jp.bool_(True),
            pc_bin=jp.int32(0), pc_score=jp.zeros(2,jp.float32),pc_steps=jp.int32(0),
            pc_old_bin=jp.int32(0),pc_good=jp.zeros(2,dtype=bool),
            pc_apply=jp.bool_(False),pc_exclude=jp.bool_(False),
            pc_used_bin=jp.int32(0),pc_mismatch=jp.bool_(False))

    def account(env, state, rewards, fall):
        info=state.info
        score=info["pc_score"]+jp.stack([rewards["tracking_lin_vel"],rewards["tracking_ang_vel"]])
        steps=info["pc_steps"]+1
        naturally=info["steps_until_next_cmd"]<=1
        timeout=(info["steps"]+1)>=env._config.episode_length
        complete=naturally & ~fall & ~timeout & (steps>=course.min_steps)
        end=naturally | fall | timeout
        info.update(pc_old_bin=info["pc_bin"],pc_used_bin=info["pc_bin"],
                    pc_good=(score/steps>course.threshold)&complete,pc_apply=complete,
                    pc_exclude=end & ~complete,pc_score=jp.where(end,0.,score),
                    pc_steps=jp.where(end,0,steps),
                    pc_mismatch=jp.any(state.obs["state"][jp.array([45,47])] != info["command"][jp.array([0,2])]))

    def sample(env,key,info):
        native=env.sample_command(key,info["command"])
        index,coords=course.sample(jax.random.fold_in(key,417),info["pc_cdf"])
        trigger=info["steps_until_next_cmd"]<=0
        info["pc_bin"]=jp.where(trigger,index,info["pc_bin"])
        return native.at[jp.array([0,2])].set(coords)

    path=Path(joystick.__file__)
    original=path.read_text()
    source=once(original,'    metrics = {}\n','    if getattr(self, "_paper_training", False):\n      _pc_init(info)\n\n    metrics = {}\n')
    source=once(source,'    rewards = {\n        k: v * self._config.reward_config.scales[k]', '    if getattr(self, "_paper_training", False):\n      _pc_account(self, state, rewards, done)\n    rewards = {\n        k: v * self._config.reward_config.scales[k]')
    source=once(source,'    state.info["command"] = jp.where(\n        state.info["steps_until_next_cmd"] <= 0,\n        self.sample_command(key1, state.info["command"]),',
        '    next_command = (_pc_sample(self, key1, state.info) if getattr(self, "_paper_training", False)\n'
        '                    else self.sample_command(key1, state.info["command"]))\n'
        '    state.info["command"] = jp.where(\n        state.info["steps_until_next_cmd"] <= 0,\n        next_command,')
    namespace=dict(vars(joystick),_pc_init=init,_pc_account=account,_pc_sample=sample)
    compile_source(path,original,source,namespace,patch_dir)
    entry=locomotion._envs["Go1JoystickFlatTerrain"]
    assert entry.func is old
    locomotion._envs["Go1JoystickFlatTerrain"]=functools.partial(namespace["Joystick"],*entry.args,**entry.keywords)


def prepare_state(env_state,course,weights):
    """Draw at true resets; leave native auto-reset history and timing intact."""
    info=env_state.info
    fresh=info["pc_fresh"]
    cdf=course.cdf(weights)
    info["pc_cdf"]=jp.broadcast_to(cdf,(fresh.shape[0],*cdf.shape))
    def initialize(state):
        active=state.info["pc_fresh"]
        keys=jax.vmap(jax.random.fold_in,in_axes=(0,None))(state.info["rng"],461)
        ids,coords=jax.vmap(course.sample,in_axes=(0,None))(keys,cdf)
        old=state.info["command"]
        command=old.at[:,jp.array([0,2])].set(jp.where(active[:,None],coords,old[:,jp.array([0,2])]))
        state.info["command"]=command
        state.info["pc_bin"]=jp.where(active,ids,state.info["pc_bin"])
        state.info["pc_fresh"]=jp.zeros_like(active)
        def update(obs):
            return {k:v.at[:,jp.array([45,47])].set(jp.where(active[:,None],
                    command[:,jp.array([0,2])],v[:,jp.array([45,47])])) for k,v in obs.items()}
        state.info["AutoResetWrapper_first_obs"]=update(state.info["AutoResetWrapper_first_obs"])
        return state.replace(obs=update(state.obs))
    return jax.lax.cond(jp.any(fresh),initialize,lambda s:s,env_state)


def patch_trainer(ppo,course,checkpoint,boot,patch_dir):
    path=Path(ppo.__file__)
    original=path.read_text()
    source=once(original,'  env_steps: types.UInt64\n','  env_steps: types.UInt64\n  paper_course: Any\n')
    source=once(source,'      env_steps=types.UInt64(hi=0, lo=0),','      env_steps=types.UInt64(hi=0, lo=0),\n      paper_course=_pc_initial(),')
    source=once(source,'    training_state, state, key = carry\n','    training_state, state, key = carry\n    state = _pc_prepare(state, training_state.paper_course.weights)\n')
    source=once(source,"      extra_fields = ['truncation', 'episode_metrics', 'episode_done']\n",
        "      extra_fields = ['truncation', 'episode_metrics', 'episode_done', *_pc_extras]\n")
    source=once(source,'    assert data.discount.shape[1:] == (unroll_length,)\n',
        '    assert data.discount.shape[1:] == (unroll_length,)\n'
        '    next_steps = training_state.env_steps + env_step_per_training_step\n'
        '    course_state, data = _pc_update(training_state.paper_course, data, state, next_steps.lo,\n'
        '                                  num_training_steps_per_epoch * env_step_per_training_step)\n')
    source=once(source,'        env_steps=training_state.env_steps + env_step_per_training_step,',
        '        env_steps=next_steps,\n        paper_course=course_state,')
    source=once(source,'    if log_training_metrics:  # log unroll metrics\n',
        '    _pc_checkpoint(next_steps.lo, (normalizer_params, params.policy, params.value), course_state)\n'
        '    if log_training_metrics:  # log unroll metrics\n')
    source=once(source,'  policy_params_fn(current_step, make_policy, params)\n\n  for it in range',
        '  _pc_boot(params)\n  policy_params_fn(current_step, make_policy, params)\n\n  for it in range')
    def update(current,data,state,next_steps,reset_period):
        raw=data.extras["state_extras"]
        f=course.bin_counts(raw["pc_old_bin"],raw["pc_good"],raw["pc_used_bin"],raw["pc_apply"],
                            raw["pc_exclude"],raw["pc_mismatch"])
        period_drop=jp.sum((state.info["pc_steps"]>0) & (next_steps%reset_period==0))
        f=f._replace(counters=f.counters.at[6].set(period_drop))
        f=jax.lax.psum(f,"i")
        new=course.update(current,f)._replace(reward_sum=current.reward_sum+jax.lax.psum(jp.sum(data.reward),"i"))
        clean={k:v for k,v in raw.items() if k not in EXTRAS}
        return new,data._replace(extras=dict(data.extras,state_extras=clean))
    ns=dict(vars(ppo),_pc_initial=course.initial,_pc_prepare=lambda s,w:prepare_state(s,course,w),
            _pc_extras=EXTRAS,_pc_update=update,_pc_checkpoint=checkpoint,_pc_boot=boot)
    compile_source(path,original,source,ns,patch_dir)
    return ns["train"]

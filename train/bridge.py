"""Native Go1 + RSL-RL bridge with a batched command episode controller."""
import jax
import jax.numpy as jnp
from jax import random

from mujoco_playground._src.locomotion.go1.joystick import Joystick, default_config
from mujoco_playground._src.locomotion.go1.randomize import domain_randomize
from mujoco_playground._src.wrapper_torch import RSLRLBraxWrapper, _jax_to_torch

from curriculum import method

COLUMNS=("vx_bin","yaw_bin","vx_cmd","yaw_cmd","r_v_sum","r_yaw_sum","episode_steps",
         "fall","episode_reward","action_change_sum")


class InstrumentedGo1(Joystick):
    """Only track feedback from the current command on the native physics path."""

    def reset(self, rng):
        state=super().reset(rng)
        state.info.update(grid_cell=jnp.zeros(2,jnp.int32),grid_totals=jnp.zeros(5),
                          grid_packet=jnp.zeros(len(COLUMNS)),steps_until_next_cmd=jnp.int32(1<<26))
        return state

    def step(self, state, action):
        cmd=state.info["command"]
        cell=state.info["grid_cell"]
        old=state.info["grid_totals"]
        out=super().step(state,action)
        rv=out.metrics["reward/tracking_lin_vel"]
        rw=out.metrics["reward/tracking_ang_vel"]/.5
        action_change=jnp.square(action-out.info["last_last_act"]).sum()
        totals=old+jnp.stack((rv,rw,jnp.float32(1),out.reward,action_change))
        out.info["grid_totals"]=totals
        out.info["grid_packet"]=jnp.concatenate((cell.astype(jnp.float32),cmd[jnp.array([0,2])],
            totals[:3],jnp.array([out.done]),totals[3:]))
        return out


class CourseBridge(RSLRLBraxWrapper):
    def __init__(self, arm, seed, settings):
        self.arm=arm
        self.episode_steps=settings["episode_steps"]
        self.threshold=settings["threshold"]
        self.bounds=tuple(settings["bounds"])
        self.rollout_steps=settings["rollout_steps"]
        self.budget=settings["updates"]*self.rollout_steps
        cfg=default_config()
        cfg.episode_length=self.episode_steps
        cfg.pert_config.enable=False
        if arm=="G-R":
            cfg.reward_config.scales.action_rate=0.
        env=InstrumentedGo1(config=cfg)
        super().__init__(env,settings["environments"],seed,self.episode_steps,1,
                         randomization_fn=domain_randomize,device_rank=0)
        self.native=env
        self.runtime_config=cfg
        self.cfg=cfg.to_dict()  # RSL-RL 3.2 logger's environment metadata contract.
        self.clock=0
        self.mask=method.initial()
        self.packets=[]
        self.config_keys=random.split(random.fold_in(self.key,973301),self.num_envs)
        native_reset=self.env.reset
        native_step=self.env.step
        command_at=self._command_at

        def reset(rng):
            state=native_reset(rng)
            return command_at(state,method.initial(),jnp.int32(0),jnp.ones(self.num_envs,bool))

        def advance(state,action,mask,clock):
            next_state=native_step(state,action)
            ended=next_state.done.astype(bool)
            packet=next_state.info["grid_packet"]
            score=packet[:,4:6]/self.episode_steps
            full=ended & (packet[:,6]==self.episode_steps) & (packet[:,7]==0) & jnp.isfinite(packet).all(axis=1)
            next_mask=(method.fixed(clock,self.budget) if arm=="F" else
                       method.update(mask,arm,packet[:,:2].astype(jnp.int32),score,full,self.threshold))
            next_state=command_at(next_state,next_mask,clock,ended)
            return next_state,next_mask

        self.reset_fn=jax.jit(reset)
        self.compiled_step=jax.jit(advance)
        self.step_fn=self._advance

    def _command_at(self, state, mask, clock, selected):
        keys=jax.vmap(lambda key:random.fold_in(key,clock))(self.config_keys)
        proposed,cell=method.sample(mask,keys,*self.bounds,self.arm)
        info=dict(state.info)
        command=jnp.where(selected[:,None],proposed,info["command"])
        info["command"]=command
        info["grid_cell"]=jnp.where(selected[:,None],cell,info["grid_cell"])
        info["grid_totals"]=jnp.where(selected[:,None],jnp.zeros_like(info["grid_totals"]),info["grid_totals"])
        info["steps_until_next_cmd"]=jnp.where(selected,1<<26,info["steps_until_next_cmd"])
        obs={k:value.at[:,45:48].set(command) for k,value in state.obs.items()}
        return state.replace(obs=obs,info=info)

    def _advance(self, state, action):
        self.clock+=1
        state,self.mask=self.compiled_step(state,action,self.mask,jnp.int32(self.clock))
        return state

    def step(self, action):
        obs,reward,done,info=super().step(action)
        self.packets.append((_jax_to_torch(self.env_state.info["grid_packet"]),done))
        return obs,reward,done,info

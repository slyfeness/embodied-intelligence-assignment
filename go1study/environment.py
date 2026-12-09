"""The inherited Go1 task with fixed per-episode commands and one planned push."""
from jax import lax, random
import jax
from jax import numpy as jnp

from mujoco_playground._src.locomotion.go1 import joystick

PACKET_COLUMNS = (
    "bin", "episode_step", "tracking_sum", "failed", "planned", "vx", "start", "duration_steps",
    "amplitude", "episode_cap", "episode_version", "recovered", "exposed", "event_start",
    "duration_seconds", "direction_x", "direction_y", "signed_force_n",
)


class CourseJoystick(joystick.Joystick):
    extra_episode_fields = ()
    extra_control_fields = ()

    def initial_sampling_controls(self):
        return {}

    def __init__(self, settings, group, updates, steps, parallel_envs, phase, weights):
        self.study = settings
        self.group = group
        self.control_steps = updates * steps
        self.course = settings["course"]
        self.push_training = phase == "push"
        self.signed_reward = weights.get("signed_reward",False)
        cfg = joystick.default_config()
        cfg.impl = settings["sim_impl"]
        cfg.naconmax = min(cfg.naconmax, max(2048, 8 * parallel_envs))
        cfg.pert_config.enable = self.push_training
        cfg.reward_config.scales.action_rate = settings["groups"].get(group,{"action_rate":-.01})["action_rate"]
        cfg.reward_config.scales.tracking_lin_vel = weights["tracking_lin_vel"]
        cfg.reward_config.scales.pose = weights["pose"]
        cap = self.course["maximum"] if group == "B0" else self.course["initial"]
        self.base_caps = jnp.full((3,),cap,dtype=jnp.float32)
        super().__init__("flat_terrain",cfg)
        self.recovery_ticks = round(settings["evaluation"]["recovery_horizon_s"]/self.dt)
        self.stable_ticks = round(settings["evaluation"]["stable_window_s"]/self.dt)

    def reset(self,rng):
        native,key=random.split(rng)
        state=super().reset(native)
        info=dict(state.info, study_rng=key, study_clock=jnp.int32(0), study_caps=self.base_caps,
                  study_version=jnp.int32(0), study_packet=jnp.zeros(len(PACKET_COLUMNS),jnp.float32))
        info.update(self.initial_sampling_controls())
        info,obs=self._start_bits(info,state.obs)
        return state.replace(info=info,obs={**state.obs,**obs})

    def sample_band(self, key, bands):
        return random.randint(key,(),0,len(bands),dtype=jnp.int32)

    def push_probability(self, band):
        return self.course["push_episode_probability"]

    def _start_bits(self, fields, observed):
        info = dict(fields)
        key,band_key,speed_key,yaw_key,enable_key,time_key,duration_key,dir_key,a_key = random.split(info["study_rng"],9)
        bands=jnp.asarray(self.study["command"]["bins"],jnp.float32)
        band=self.sample_band(band_key,bands)
        low,high=bands[band]
        fraction=info["study_clock"]/self.control_steps
        command_config=self.study["command"]
        scale=1.0
        if not self.push_training:
            ramp=jnp.minimum(fraction/command_config["ramp_budget_fraction"],1.)
            scale=command_config["start_scale"]+(1-command_config["start_scale"])*ramp
        vx=random.uniform(speed_key,(),minval=low,maxval=high)*scale
        yaw=random.uniform(yaw_key,(),minval=command_config["yaw_range"][0],
                           maxval=command_config["yaw_range"][1])*scale
        command=jnp.array([vx,0.,yaw],dtype=jnp.float32)
        duration=random.uniform(duration_key,(),minval=self._config.pert_config.kick_durations[0],
                                maxval=self._config.pert_config.kick_durations[1])
        start_s=random.uniform(time_key,(),minval=self.course["push_time_s"][0],maxval=self.course["push_time_s"][1])
        angle=random.uniform(dir_key,(),minval=0.,maxval=2*jnp.pi)
        episode_cap=info["study_caps"][band]
        planned=jnp.bool_(self.push_training) & random.bernoulli(enable_key,self.push_probability(band))
        amplitude=jnp.where(planned,random.uniform(a_key,())*episode_cap,0.)
        info.update(
            study_rng=key, command=command, steps_until_next_cmd=jnp.int32(self._config.episode_length+1),
            last_act=jnp.zeros_like(info["last_act"]),last_last_act=jnp.zeros_like(info["last_last_act"]),
            feet_air_time=jnp.zeros_like(info["feet_air_time"]),last_contact=jnp.zeros_like(info["last_contact"]),
            swing_peak=jnp.zeros_like(info["swing_peak"]),
            steps_until_next_pert=jnp.rint(start_s/self.dt).astype(jnp.int32),
            pert_duration_seconds=duration,pert_duration=jnp.rint(duration/self.dt).astype(jnp.int32),
            steps_since_last_pert=jnp.int32(0),pert_steps=jnp.int32(0),pert_dir=jnp.array([jnp.cos(angle),jnp.sin(angle),0.]),
            pert_mag=jnp.float32(amplitude),study_planned=planned,study_episode_cap=episode_cap,
            study_episode_version=info["study_version"],study_bin=band,study_elapsed=jnp.int32(0),
            study_track=jnp.float32(0),study_exposed=jnp.bool_(False),study_stable=jnp.int32(0),
            study_recovered=jnp.bool_(False),
        )
        obs={name:observed[name].at[33:45].set(0).at[45:48].set(command)
             for name in ("state","privileged_state")}
        return info,obs

    def _maybe_apply_perturbation(self,state):
        def apply(value):
            info=dict(value.info)
            info["steps_since_last_pert"]=info["steps_until_next_pert"]
            info["pert_steps"]=age
            return super(CourseJoystick,self)._maybe_apply_perturbation(value.replace(info=info))
        def empty(value):
            return value.replace(data=value.data.replace(xfrc_applied=jnp.zeros_like(value.data.xfrc_applied)))
        age=state.info["study_elapsed"]-state.info["steps_until_next_pert"]
        inside=state.info["study_planned"] & (age>=0) & (age<=state.info["pert_duration"])
        return lax.cond(inside,apply,empty,state)

    def step(self,state,action):
        out=super().step(state,action)
        if self.signed_reward:
            total=sum(out.metrics["reward/"+term] for term in self._config.reward_config.scales)
            out=out.replace(reward=jnp.minimum(total*self.dt,10000.))
        info=out.info
        force=jnp.dot(out.data.xfrc_applied[self._torso_body_id,:3],info["pert_dir"])
        exposed=info["study_exposed"] | (jnp.abs(force)>self.course["force_epsilon"])
        error=jnp.linalg.norm(self.get_local_linvel(out.data)[:2]-info["command"][:2])
        w,x,y,z=out.data.qpos[3:7]
        roll=jnp.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=jnp.arcsin(jnp.clip(2*(w*y-z*x),-1.,1.))
        ev=self.study["evaluation"]
        bound=ev["stable_attitude_deg"]*jnp.pi/180
        stable=(error<ev["stable_velocity_error"]) & (jnp.abs(roll)<bound) & (jnp.abs(pitch)<bound)
        age=info["study_elapsed"]-info["steps_until_next_pert"]
        after=age-info["pert_duration"]-1
        stable_count=jnp.where(exposed & (after>=0) & (after<self.recovery_ticks) & stable,info["study_stable"]+1,0)
        recovered=info["study_recovered"] | (stable_count>=self.stable_ticks)
        info["study_exposed"]=exposed
        info["study_stable"]=stable_count
        info["study_recovered"]=recovered
        info["study_elapsed"]+=1
        info["study_clock"]+=1
        info["study_track"]+=jnp.exp(-error**2/.25)
        info["study_packet"]=jnp.stack([
            info["study_bin"],info["study_elapsed"],info["study_track"],out.done,info["study_planned"],
            info["command"][0],info["steps_until_next_pert"],info["pert_duration"],info["pert_mag"],
            info["study_episode_cap"],info["study_episode_version"],recovered,exposed,
            info["study_planned"] & (age==0),info["pert_duration_seconds"],info["pert_dir"][0],info["pert_dir"][1],force,
        ]).astype(jnp.float32)
        return out

    def batched_step(self,wrapped,state,action):
        after=wrapped.step(state,action)
        names=("study_rng","study_planned","study_bin","study_elapsed","study_track","study_exposed",
               "study_episode_cap","study_episode_version","study_recovered","study_stable","command",
               "steps_until_next_cmd","last_act","last_last_act","feet_air_time","last_contact","swing_peak",
               "steps_until_next_pert","pert_duration_seconds","pert_duration","steps_since_last_pert","pert_steps",
               "pert_dir","pert_mag")+self.extra_episode_fields
        fields={name:after.info[name] for name in names}
        fields.update(study_clock=after.info["study_clock"],study_caps=after.info["study_caps"],
                      study_version=after.info["study_version"])
        fields.update({name:after.info[name] for name in self.extra_control_fields})
        init_info,init_obs=jax.vmap(self._start_bits)(fields,after.obs)
        def choose(old,new):
            mask=after.done.reshape((after.done.shape[0],)+(1,)*(old.ndim-1))
            return jnp.where(mask,new,old)
        updated=dict(after.info)
        updated.update({name:choose(fields[name],init_info[name]) for name in names})
        obs={**after.obs,**{name:choose(after.obs[name],initial) for name,initial in init_obs.items()}}
        return after.replace(info=updated,obs=obs)

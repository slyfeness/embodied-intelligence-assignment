"""Use frozen shared t0 evidence while retaining the native V6 PPO path."""
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax import random

from go1study.learnability import ChallengeCourse
from go1study.learnability_env import LearnabilityEnv
from go1study.project import ROOT, load_json, write_json
from go1study.v6_session import V6Session
from tools.v6_probe import run_probe
from tools.v7_capability import sha


class V7Env(LearnabilityEnv):
    def __init__(self,*args,sampler,speed,no_force,**kwargs):
        super().__init__(*args,sampler=sampler,**kwargs)
        self.speed=jnp.asarray(speed,jnp.float32)
        self.no_force=jnp.asarray(no_force,jnp.float32)

    def sample_band(self,key,bands):
        return jnp.minimum(jnp.sum(random.uniform(key)>=jnp.cumsum(self.speed)),len(bands)-1).astype(jnp.int32)

    def push_probability(self,band):
        return 1-self.no_force[band]


class V7Session(V6Session):
    def __init__(self,label,item,source,folder):
        self.arm=item["group"]
        self.seed=item["seed"]
        self.label=label
        self.smoke=item.get("smoke",False)
        self.folder=folder
        self.target=ROOT/"results"/"v7_periodic_probes"/label
        evidence=ROOT/item["shared_probe"]
        assert sha(evidence)==item["shared_probe_sha256"]
        frozen=load_json(evidence)
        assert sha(source)==frozen["checkpoint_sha256"]==item["source_sha256"]
        assert sha(evidence.parent/"episodes.csv")==frozen["episode_sha256"]
        assert sha(evidence.parent/"cases.json")==frozen["case_sha256"]
        spec=load_json(ROOT/"configs/v6.json")
        period=[0] if self.arm!="D2" else ([0,1] if self.smoke else [0,100,200])
        # A1 and A2 use the static D1 disturbance probabilities.
        sampling_arm="D1" if self.arm in ("A1","A2") else self.arm
        self.sampler=ChallengeCourse(sampling_arm,spec["challenge_fraction"],spec["exploration"],period)
        first=self.sampler.probe(0,frozen["counts"],frozen["n"])
        assert first["q"]==frozen["q"]
        self.rows=[first|{"probe":load_json(evidence.parent/"receipt.json"),"shared_probe_sha256":sha(evidence)}]
        self.set_probs=item["set_probs"]
        self.speed=item["speed_probabilities"]
        self.no_force=item["conditional_no_force"]
        assert np.isclose(sum(self.speed),1) and np.isclose(np.dot(self.speed,self.no_force),.3)
        write_json(self.folder/"sampling_decisions.json",self.rows)

    def course_factory(self):
        if self.set_probs:
            return partial(V7Env,sampler=self.sampler,speed=self.speed,no_force=self.no_force)
        return partial(LearnabilityEnv,sampler=self.sampler) if self.arm.startswith("D") else None

    def make_scheduler(self,course,mode):
        return super().make_scheduler(course,"fixed" if self.arm in ("A1","A2") else mode)

    def perform_probe(self,checkpoint,update,runner=None):
        receipt=run_probe(checkpoint,self.seed,update,target=self.target/f"{update:04d}",
                          runner=runner,smoke=self.smoke,seed_base=716002)
        decision=self.sampler.probe(update,receipt["counts"],receipt["n"])
        self.rows.append(decision|{"probe":receipt})
        write_json(self.folder/"sampling_decisions.json",self.rows)
        return decision



    def timeline(self,n,scheduler):
        import json
        row=dict(update=n,version=scheduler.version,caps=scheduler.caps.tolist(),q=self.sampler.q,
                 rho=self.sampler.rho if self.arm in ("D0","D1","D2","A1","A2") else None,
                 speed_probabilities=self.speed,
                 conditional_no_force=([1.]*3 if self.arm=="C0" else self.no_force))
        with (self.folder/"sampling_timeline.jsonl").open("a") as stream:
            stream.write(json.dumps(row,separators=(",",":"))+"\n")

    def finish(self,state,steps,forces):
        proof=super().finish(state,steps,forces)
        shared=self.rows[0]["probe"]["cost"]
        proof["referenced_shared_probe_environment_steps"]=shared["actual_environment_steps"]
        proof["referenced_shared_probe_wall_seconds"]=shared["wall_seconds"]
        proof["probe_environment_steps"]-=shared["actual_environment_steps"]
        proof["probe_wall_seconds"]-=shared["wall_seconds"]
        proof["probe_rounds"]-=1
        return proof

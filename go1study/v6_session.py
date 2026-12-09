"""Keep one native PPO runner while installing versioned new-episode sampling."""
from functools import partial

import jax.numpy as jnp
import numpy as np

from go1study.learnability import ChallengeCourse
from go1study.learnability_env import LearnabilityEnv
from go1study.project import ROOT, load_json, write_json
from go1study.scheduler import CapScheduler
from tools.v6_probe import run_probe, tensor_digest


class ProbeOnlyCaps(CapScheduler):
    def register(self,*args,**kwargs):
        return False

    def maybe_update(self,completed_updates):
        return None


class V6Session:
    def __init__(self,label,item,source,folder):
        self.arm=item["group"]
        self.seed=item["seed"]
        self.label=label
        self.smoke=item.get("smoke",False)
        self.target=ROOT/"results"/("probe_smoke" if self.smoke else "probes")/label
        self.folder=folder
        spec=load_json(ROOT/"configs/v6.json")
        self.sampler=ChallengeCourse(self.arm,spec["challenge_fraction"],spec["exploration"],
                                     [0,2] if self.smoke else spec["probe_rounds"])
        self.rows=[]
        self.perform_probe(source,0)

    def perform_probe(self,checkpoint,update,runner=None):
        cap=self.sampler.cap if self.arm=="B1-P" else None
        receipt=run_probe(checkpoint,self.seed,update,target=self.target/f"{update:04d}",
                          frontier_cap=cap,runner=runner,smoke=self.smoke)
        decision=self.sampler.probe(update,receipt["counts"],receipt["n"])
        entry=decision|{"probe":receipt}
        self.rows.append(entry)
        write_json(self.folder/"sampling_decisions.json",[r for r in self.rows])
        return decision

    def course_factory(self):
        return partial(LearnabilityEnv,sampler=self.sampler) if self.arm.startswith("D") else None

    def make_scheduler(self,course,mode):
        if self.arm.startswith("D"):
            out=ProbeOnlyCaps(course,"fixed")
            return out
        if self.arm=="B1-P":
            return ProbeOnlyCaps(course,"probe")
        return CapScheduler(course,mode)

    def initial(self,runner,scheduler):
        assert tensor_digest(runner.alg.policy.state_dict())==self.rows[0]["probe"]["model_and_normalizers"]
        self.timeline(0,scheduler)

    def update_at(self,n,checkpoint,runner,scheduler):
        if n in self.sampler.rounds:
            old_version=scheduler.version
            self.perform_probe(checkpoint,n,runner)
            bridge=runner.env
            info=bridge.env_state.info
            if self.arm=="D2":
                info["v6_probabilities"]=jnp.broadcast_to(jnp.asarray(self.sampler.q,jnp.float32),(bridge.num_envs,3))
                scheduler.version=self.sampler.version
            if self.arm=="B1-P":
                scheduler.version=self.sampler.version
                scheduler.caps[:]=self.sampler.cap
                info["study_caps"]=jnp.broadcast_to(jnp.asarray(scheduler.caps),(bridge.num_envs,3))
            if self.arm in ("D2","B1-P"):
                assert scheduler.version==old_version+1
                info["study_version"]=jnp.full((bridge.num_envs,),scheduler.version,jnp.int32)
        self.timeline(n,scheduler)

    def timeline(self,n,scheduler):
        import json
        row=dict(update=n, version=scheduler.version, caps=scheduler.caps.tolist(),
                 q=self.sampler.q, rho=self.sampler.rho if self.arm.startswith("D") else None)
        with (self.folder/"sampling_timeline.jsonl").open("a") as stream:
            stream.write(json.dumps(row,separators=(",",":"))+"\n")

    def finish(self,state,steps,forces):
        info=state.info
        names=("study_elapsed","study_bin","study_episode_cap","study_episode_version","study_planned",
               "pert_mag","study_exposed","study_recovered","steps_until_next_pert")
        columns={k:np.asarray(info[k]).tolist() for k in names}
        assert len({len(v) for v in columns.values()})==1
        write_json(self.folder/"right_censored.json",{"control_step":steps,"fields":columns,"force_N":forces})
        assert [r["update"] for r in self.rows]==list(self.sampler.rounds)
        return {"probe_rounds":len(self.rows),"probe_numerical_episodes":sum(r["probe"]["numerical"] for r in self.rows),
                "probe_environment_steps":sum(r["probe"]["cost"]["actual_environment_steps"] for r in self.rows),
                "probe_wall_seconds":sum(r["probe"]["cost"]["wall_seconds"] for r in self.rows)}

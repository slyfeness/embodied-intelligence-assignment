"""Record all completed episodes including planned pushes that never occurred."""
import gzip
import json
from dataclasses import asdict

import numpy as np

from go1study.environment import PACKET_COLUMNS


class EpisodeLedger:
    def __init__(self,folder,scheduler,episode_length,dt,detailed=False):
        self.course=scheduler
        self.length=episode_length
        self.dt=dt
        self.episodes=gzip.open(folder/"episodes.jsonl.gz","wt",compresslevel=2)
        self.updates=(folder/"course_updates.jsonl").open("w",buffering=1)
        self.events={}
        self.active_forces=set()
        self.total_episodes=self.exposed_episodes=self.event_total=0
        self.steps=0
        self.detailed=detailed
        self.expired_frontier=[0,0,0]
        self.updates.write(json.dumps({"iteration":0,"caps":scheduler.caps.tolist(),"version":scheduler.version})+"\n")

    def consume(self,rollout,iteration):
        col={name:i for i,name in enumerate(PACKET_COLUMNS)}
        counters={k:[0,0,0] for k in ("completed","survived","task_success","planned","pre_push_failure",
                                       "recovered","course_success","feedback_included")}
        for data in rollout:
            self.steps+=1
            for env in np.flatnonzero(data[:,col["event_start"]]):
                self.events[int(env)]=[]
                self.active_forces.add(int(env))
                self.event_total+=1
            for env in tuple(self.active_forces):
                force=self.events[env]
                force.append(float(data[env,col["signed_force_n"]]))
                if len(force)>data[env,col["duration_steps"]] or data[env,-2]:
                    self.active_forces.remove(env)
            for env in np.flatnonzero(data[:,-2]):
                row=data[env]
                steps=int(row[col["episode_step"]])
                failed=bool(row[col["failed"]])
                survived=bool(row[-1] and not failed and steps>=self.length)
                track=float(row[col["tracking_sum"]])/self.length
                planned=bool(row[col["planned"]])
                exposed=bool(row[col["exposed"]])
                recovered=bool(row[col["recovered"]])
                start=int(row[col["start"]])
                early=bool(planned and failed and steps<=start)
                amp,cap=float(row[col["amplitude"]]),float(row[col["episode_cap"]])
                version=int(row[col["episode_version"]])
                band=int(row[col["bin"]])
                course_success=bool(recovered and survived)
                task_success=bool(survived and track>=.8)
                if self.detailed and planned and version!=self.course.version and amp>=self.course.params["frontier_fraction"]*cap:
                    self.expired_frontier[band]+=1
                included=self.course.register(band,course_success,planned=planned,version=version,
                                               amplitude=amp,episode_cap=cap)
                force=self.events.pop(int(env),[])
                result={"env":int(env),"control_step":self.steps,"iteration":iteration,"speed_bin":band,
                        "vx":float(row[col["vx"]]),"steps":steps,"tracking_over_horizon":track,
                        "planned_push":planned,"start_tick":start,"amplitude":amp,
                        "cap_at_episode_start":cap,"episode_version":version,"active_version_at_completion":self.course.version,
                        "duration_steps":int(row[col["duration_steps"]]),"duration_s":float(row[col["duration_seconds"]]),
                        "direction":[float(row[col["direction_x"]]),float(row[col["direction_y"]])],
                        "force_N":force,"peak_abs_force_N":max((abs(f) for f in force),default=0.),
                        "actual_impulse_Ns":self.dt*sum(force),"experienced_force":exposed,
                        "failed_before_push":early,"recovered":recovered,"survived":survived,
                        "course_success":course_success,"task_success":task_success,"time_limit":bool(row[-1]),
                        "feedback_included":included}
                self.episodes.write(json.dumps(result,separators=(",",":"))+"\n")
                self.total_episodes+=1
                self.exposed_episodes+=exposed
                for key,value in zip(counters,(1,survived,task_success,planned,early,recovered,course_success,included)):
                    counters[key][band]+=value
        decision=self.course.maybe_update(iteration)
        row={"iteration":iteration,"caps":self.course.caps.tolist(),"version":self.course.version,
             "finished_episodes":self.total_episodes,"exposed_episodes":self.exposed_episodes,
             "events":self.event_total,"episode_counts_by_speed":counters,
             "decision":asdict(decision) if decision else None}
        if self.detailed and decision is not None:
            row["expired_frontier_since_last_check"]=self.expired_frontier
            self.expired_frontier=[0,0,0]
            if min(decision.seen)<self.course.params["min_episodes"]:
                reason="insufficient_feedback"
            elif self.course.mode not in ("global","speed"):
                reason=f"{self.course.mode}_schedule"
            elif decision.previous==decision.current:
                reason="all_caps_held_by_threshold_or_bound"
            else:
                reason="at_least_one_cap_changed"
            row["decision_reason"]=reason
            row["global_average_success"]=sum(decision.rates)/3 if all(r is not None for r in decision.rates) else None
        self.updates.write(json.dumps(row,separators=(",",":"))+"\n")
        return row

    def close(self):
        self.episodes.close()
        self.updates.close()

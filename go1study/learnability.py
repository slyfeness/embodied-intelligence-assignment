"""V6 scoring and update rules. These operations never touch PPO."""
import math

import numpy as np


def score(p):
    values=np.asarray(p,dtype=float)
    if not np.isfinite(values).all() or (values<0).any() or (values>1).any():
        raise ValueError("Invalid binomial probability")
    return 4*values*(1-values)


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    factor=1+z*z/n
    radius=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/factor
    center=(p+z*z/(2*n))/factor
    return max(0.,center-radius),min(1.,center+radius)


def sampling_plan(counts,n,epsilon):
    counts=np.asarray(counts)
    if (counts.shape!=(3,3) or n<1 or counts.dtype.kind not in "iu" or
            np.any(counts<0) or np.any(counts>n) or not 0<epsilon<=1):
        raise ValueError("Expected three speeds and intervals with complete binomial denominators")
    p=counts/n
    scores=score(p)
    global_scores=scores.mean(axis=0)
    total=global_scores.sum()
    q=(1-epsilon)*global_scores/total + epsilon/3 if total else np.repeat(1/3,3)
    if not (np.isfinite(q).all() and (q>=epsilon/3-1e-12).all() and abs(q.sum()-1)<1e-12):
        raise ValueError("Invalid challenge distribution")
    return {"p":p.tolist(),"scores":scores.tolist(),"global_scores":global_scores.tolist(),
            "q":q.tolist(),"interval_95":[[wilson(k,n) for k in band] for band in counts]}


class ChallengeCourse:
    def __init__(self, arm, rho, epsilon, rounds):
        self.arm=arm
        self.rho=rho
        self.epsilon=epsilon
        self.rounds=tuple(rounds)
        self.q=[1/3]*3
        self.initial_q=None
        self.cap=3.
        self.version=0
        self.last=-1

    def probe(self,update,counts,n):
        remaining=[step for step in self.rounds if step>self.last]
        if not remaining or update!=remaining[0]:
            raise ValueError("Probe falls outside the ordered frozen schedule")
        analysis={}
        previous_cap=self.cap
        if self.arm=="B1-P":
            k=np.asarray(counts)
            if k.shape!=(3,1) or np.any(k<0) or np.any(k>n) or n<1:
                raise ValueError("Expected per-speed frontier counts")
            rates=(k[:,0]/n).tolist()
            analysis={"frontier_p":rates,"interval_95":[wilson(x[0],n) for x in k]}
            if update:
                mean=float(np.mean(rates))
                self.cap=round(min(6.,max(.3,self.cap+(.3 if mean>=.8 else -.3 if mean<.6 else 0))),5)
                self.version+=1
        else:
            analysis=sampling_plan(counts,n,self.epsilon)
            if self.arm=="D2" or self.arm=="D1" and update==0:
                self.q=analysis["q"]
                if update:
                    self.version+=1
        if self.initial_q is None:
            self.initial_q=self.q.copy()
        self.last=update
        return analysis|{"update":update,"applied_q":self.q.copy(),"version":self.version,
                         "probe_cap":previous_cap,"applied_cap":self.cap,"rho":self.rho,
                         "tv_from_zero":sum(abs(a-b) for a,b in zip(self.q,self.initial_q,strict=True))/2}

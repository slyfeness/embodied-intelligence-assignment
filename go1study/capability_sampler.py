"""V7 static speed allocation and a fixed marginal no-force constraint."""
import numpy as np


def speed_plan(rates, eta=.5):
    rates=np.asarray(rates,dtype=float)
    if rates.shape!=(3,) or not np.isfinite(rates).all() or np.any((rates<0)|(rates>1)) or not 0<=eta<=1:
        raise ValueError("Expected three finite strict success rates")
    gap=1-rates
    return np.full(3,1/3) if gap.sum()==0 else (1-eta)/3+eta*gap/gap.sum()


def no_force_plan(speed, weakest, delta=.1):
    w=np.asarray(speed,dtype=float)
    if w.shape!=(3,) or np.any(w<=0) or not np.isclose(w.sum(),1) or weakest not in range(3):
        raise ValueError("Expected a frozen three-band speed distribution")
    out=np.full(3,.3-delta*w[weakest]/(1-w[weakest]))
    out[weakest]=.3+delta
    if np.any((out<0)|(out>1)) or not np.isclose(w@out,.3):
        raise ValueError("The requested conditional rates must preserve the marginal budget")
    return out


def validate_pairing(start, courses):
    names=("checkpoint_sha256","episode_sha256","case_sha256","q")
    a={k:start[k] for k in names}
    for course in courses:
        if {k:course[k] for k in names}!=a:
            raise ValueError("Arms must share the same initial checkpoint, probe and q")

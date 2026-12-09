"""Select the new episode's disturbance without changing native commands or force."""
from jax import random
from jax import numpy as jnp

from go1study.v3_training import MeasuredCourse


def mixture(planned, draw, rho, q):
    challenge=draw[0]<rho
    index=jnp.minimum(jnp.sum(draw[1]>=jnp.cumsum(q)),2)
    lo=jnp.where(challenge,3+index,0).astype(jnp.float32)
    hi=jnp.where(challenge,4+index,3).astype(jnp.float32)
    a=jnp.minimum(lo+(hi-lo)*draw[2],jnp.nextafter(hi,lo))
    return jnp.where(planned,a,0.)


class LearnabilityEnv(MeasuredCourse):
    extra_control_fields=("v6_probabilities",)

    def __init__(self,*args,sampler,**kw):
        super().__init__(*args,**kw)
        self.sampler=sampler
        self.base_caps=jnp.full((3,),6.,dtype=jnp.float32)

    def initial_sampling_controls(self):
        return {"v6_probabilities":jnp.asarray(self.sampler.q,dtype=jnp.float32)}

    def _start_bits(self,fields,observed):
        info,obs=super()._start_bits(fields,observed)
        key=random.fold_in(fields["study_rng"],141771)
        draw=random.uniform(key,(3,))
        info["pert_mag"]=mixture(info["study_planned"],draw,self.sampler.rho,fields["v6_probabilities"])
        return info,obs

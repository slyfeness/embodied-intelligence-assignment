"""Binned joint and marginal command distributions for four-device Brax PPO."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class State(NamedTuple):
    weights: jax.Array
    exposure: jax.Array
    counters: jax.Array
    reward_sum: jax.Array


class Feedback(NamedTuple):
    joint: jax.Array
    linear: jax.Array
    yaw: jax.Array
    exposure: jax.Array
    counters: jax.Array


class Curriculum:
    def __init__(self, config, method):
        self.method=method
        self.low=config["target_low"]
        self.high=config["target_high"]
        self.width=config["bin_width"]
        self.n=int(round((self.high-self.low)/self.width))
        self.size=self.n*self.n
        assert method in ("A","B","G","G-R")
        assert np.isclose(self.n*self.width,self.high-self.low)
        self.increment=config["weight_increment"]
        self.threshold=jnp.asarray([config["linear_threshold"],config["yaw_threshold"]],jnp.float32)
        self.min_steps=config["minimum_completed_segment_steps"]
        centers=self.low+self.width*(np.arange(self.n)+.5)
        d=np.abs(centers[:,None]-centers[None,:])
        self.neighbors=(d<=config["neighborhood_radius"]).astype(np.int32)
        self.neighbors2=np.kron(self.neighbors,self.neighbors)
        self.enabled=((centers>=config["initial_low"]) & (centers<=config["initial_high"])).astype(np.float32)
        assert self.enabled.any()

    def initial(self):
        if self.method=="A":
            weight=jnp.ones(self.size,jnp.float32)
        elif self.method=="B":
            weight=jnp.asarray(np.tile(self.enabled,2))
        else:
            weight=jnp.asarray(np.outer(self.enabled,self.enabled).reshape(-1))
        return State(weight,jnp.zeros(self.size,jnp.int32),jnp.zeros(7,jnp.int32),jnp.float32(0.))

    def distribution(self,weights):
        if self.method=="B":
            vx,yaw=weights.reshape((2,self.n))
            out=jnp.outer(vx/jnp.sum(vx),yaw/jnp.sum(yaw)).reshape(-1)
            return out
        return weights/jnp.sum(weights)

    def cdf(self,weights):
        if self.method=="B":
            axis=weights.reshape(2,self.n)
            return jnp.cumsum(axis/jnp.sum(axis,axis=1,keepdims=True),axis=1).at[:,-1].set(1.).reshape(-1)
        return jnp.cumsum(self.distribution(weights)).at[-1].set(1.)

    def sample(self,key,cdf):
        k1,k2=jax.random.split(key)
        if self.method=="B":
            u=jax.random.uniform(k1,(2,),dtype=jnp.float32)
            coord=jax.vmap(lambda row,value:jnp.searchsorted(row,value,side="right"))(cdf.reshape((2,self.n)),u)
            coord=jnp.clip(coord,0,self.n-1).astype(jnp.int32)
            index=coord[0]*self.n+coord[1]
        else:
            u=jax.random.uniform(k1,(),dtype=jnp.float32)
            index=jnp.clip(jnp.searchsorted(cdf,u,side="right"),0,self.size-1).astype(jnp.int32)
            coord=jnp.stack([index//self.n,index%self.n])
        low=self.low+self.width*coord
        xy=low+self.width*jax.random.uniform(k2,(2,),dtype=jnp.float32)
        xy=jnp.minimum(xy,jnp.nextafter(low+self.width,low))
        return index,xy

    def counts(self,idx,score,valid,used,incomplete):
        ok=(jnp.asarray(score)>self.threshold) & jnp.asarray(valid)[...,None]
        return self.bin_counts(idx,ok,used,jnp.asarray(valid),jnp.asarray(incomplete))

    def bin_counts(self,idx,ok,used,completed,incomplete,disagreement=None):
        if disagreement is None:
            disagreement=jnp.zeros_like(completed)
        idx=jnp.asarray(idx).ravel()
        both=ok[...,0]&ok[...,1]
        counts=lambda values,mask,n:jnp.bincount(values,weights=jnp.asarray(mask,jnp.int32).ravel(),length=n)
        return Feedback(counts(idx,both,self.size),counts(idx//self.n,ok[...,0],self.n),
                        counts(idx%self.n,ok[...,1],self.n),
                        counts(jnp.asarray(used).ravel(),jnp.ones_like(used),self.size),
                        jnp.stack([jnp.sum(completed),jnp.sum(incomplete),jnp.sum(ok[...,0]),
                                   jnp.sum(ok[...,1]),jnp.sum(both),jnp.sum(disagreement),jnp.int32(0)]).astype(jnp.int32))

    def update(self,state,feedback):
        w=state.weights
        if self.method=="B":
            n=jnp.stack([feedback.linear,feedback.yaw])
            additions=n@self.neighbors.T+(n>0)
            w=jnp.clip(w.reshape(2,self.n)+self.increment*additions,0,1).reshape(-1)
        if self.method in ("G","G-R"):
            n=feedback.joint
            additions=self.neighbors2@n+(n>0)
            w=jnp.clip(w+self.increment*additions,0,1)
        return State(w,state.exposure+feedback.exposure,state.counters+feedback.counters,state.reward_sum)

    def save(self,path,state):
        with open(path,"wb") as fd:
            np.savez_compressed(fd,method=self.method,**dict(zip(State._fields,state,strict=True)))

    def load(self,path):
        with np.load(path) as data:
            assert data["method"].item()==self.method
            return State(*(jnp.asarray(data[k]) for k in State._fields))

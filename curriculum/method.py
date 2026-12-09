"""Fixed, two-marginal, and four-neighbor task curricula."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import random
import numpy as np


def initial():
    return fixed(0, 1_000)


def fixed(step, budget):
    bins = jnp.arange(6)
    ring = jnp.int32(step >= budget * .25) + jnp.int32(step >= budget * .5)
    band = (bins >= 2-ring) & (bins <= 3+ring)
    return band[:,None] & band[None,:]


def _neighbor_1d(selected):
    left=jnp.concatenate((selected[1:],jnp.zeros(1,bool)))
    right=jnp.concatenate((jnp.zeros(1,bool),selected[:-1]))
    return left|right


def _neighbor_2d(selected):
    top=jnp.concatenate((selected[1:,:],jnp.zeros((1,6),bool)),axis=0)
    bottom=jnp.concatenate((jnp.zeros((1,6),bool),selected[:-1,:]),axis=0)
    left=jnp.concatenate((selected[:,1:],jnp.zeros((6,1),bool)),axis=1)
    right=jnp.concatenate((jnp.zeros((6,1),bool),selected[:,:-1]),axis=1)
    return top|bottom|left|right


def update(mask, method, cells, score, complete, threshold):
    """Expand from the previous commands, with duplicate results OR-reduced."""
    row,col=cells.T
    if method=="B":
        x=jnp.zeros(6,bool).at[row].max(complete & (score[:,0]>=threshold))
        yaw=jnp.zeros(6,bool).at[col].max(complete & (score[:,1]>=threshold))
        return (mask.any(axis=1)|_neighbor_1d(x))[:,None] & (mask.any(axis=0)|_neighbor_1d(yaw))[None,:]
    if method in ("G","G-R"):
        scored=complete & (score>=threshold).all(axis=1)
        selected=jnp.zeros((6,6),bool).at[row,col].max(scored)
        return mask | _neighbor_2d(selected)
    raise ValueError(f"Adaptive feedback is undefined for {method}")


def _draw(mask,value):
    cdf=jnp.cumsum(mask)
    return (value[...,None]*cdf[-1]>=cdf).sum(axis=-1)


def sample(mask,keys,forward,yaw,method="G"):
    """Two independent draws for the Box marginals, a joint draw otherwise."""
    u=jax.vmap(lambda key:random.uniform(key,(4,)))(keys)
    if method=="B":
        vxbin=_draw(mask.any(axis=1),u[:,0])
        wbin=_draw(mask.any(axis=0),u[:,1])
    else:
        flat=_draw(mask.ravel(),u[:,0])
        vxbin,wbin=flat//6,flat%6
    cells=jnp.stack((vxbin,wbin),axis=1)
    commands=jnp.stack(((vxbin+u[:,2])*forward/3-forward,jnp.zeros(len(keys)),
                        (wbin+u[:,3])*yaw/3-yaw),axis=1)
    return commands,cells


def save_state(path,mask,iterations,method,bounds,threshold):
    path=Path(path)
    draft=path.with_suffix(".tmp")
    state=dict(mask=np.asarray(mask).tolist(),iterations=int(iterations),method=method,
               bounds=list(bounds),threshold=float(threshold))
    draft.write_text(json.dumps(state,indent=2)+"\n")
    draft.replace(path)


def load_state(path):
    state=json.loads(Path(path).read_text())
    mask=np.asarray(state["mask"])
    if mask.shape!=(6,6) or mask.dtype.kind!="b" or not mask.any():
        raise ValueError("Invalid saved curriculum mask")
    if state["method"] not in ("F","B","G","G-R") or state["iterations"]<0:
        raise ValueError("Invalid saved curriculum method or clock")
    return state

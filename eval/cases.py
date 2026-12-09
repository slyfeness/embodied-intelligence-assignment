"""Lock the exact flat, slope, force-paired and sensory-noise cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np


def cases(config):
    settings=config["evaluation"]
    rng=np.random.default_rng(settings["seed"])
    repetitions=settings["episodes_per_case"]
    def example(v,w,cell,seed=None,**kw):
        return dict(vx=float(v),yaw=float(w),cell=cell,seed=int(rng.integers(2**31)) if seed is None else int(seed),
                    **kw)
    flat=[]
    xb=np.linspace(-config["bounds"][0],config["bounds"][0],7)
    wb=np.linspace(-config["bounds"][1],config["bounds"][1],7)
    for i,j in np.ndindex(6,6):
        # Independent Latin-hypercube positions inside each cell.
        v=(np.arange(repetitions)+rng.random(repetitions))/repetitions
        w=(rng.permutation(repetitions)+rng.random(repetitions))/repetitions
        for a,b in zip(v,w,strict=True):
            flat.append(example(xb[i]+a*(xb[i+1]-xb[i]),wb[j]+b*(wb[j+1]-wb[j]),[i,j]))
    def fixed(commands):
        return [example(v,w,None) for v,w in commands for _ in range(repetitions)]
    push=[]
    for i in range(repetitions):
        base=example(.8,0,None,pair=i,direction=1 if i%2==0 else -1)
        push.extend([base|{"peak_n":0.},base|{"peak_n":settings["push_peak_n"]}])
    noise=fixed([(-1.2,0),(.4,0),(.8,.6),(1.2,-.6),(0,1),(0,-1)])
    assert len(flat)==6*6*repetitions
    out={"main":flat,"straight":fixed([(.4,0),(.8,0),(1.2,0)]),
         "slope":fixed([(.4,0),(.4,.5)]),"push":push,
         "noise0":noise,"noise1":noise,"noise2":noise}
    return dict(seed=settings["seed"],cases=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    obj=cases(json.loads(a.config.read_text()))
    if a.output.exists():
        assert json.loads(a.output.read_text())==obj
    else:
        a.output.write_text(json.dumps(obj,indent=2)+"\n")

if __name__=="__main__":
    main()

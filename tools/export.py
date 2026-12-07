"""TorchScript exports for the two preselected seed-101 actors."""
import argparse

import torch
from torch import nn

from eval.model import load_actor
from go1study.project import ROOT,digest,write_json


class ActorGraph(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.normalization=native.actor_obs_normalizer
        self.actor=native.actor

    def forward(self, inputs):
        return self.actor(self.normalization(inputs)).clamp(-1.,1.)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    receipt=[]
    for group in ("B0", "B2"):
        seed=9001 if args.smoke else 101
        location=ROOT/"logs"/("smoke" if args.smoke else "train")/group/str(seed)/"final.pt"
        raw=load_actor(location,"cpu")
        wrapper=ActorGraph(raw).eval()
        dummy=torch.zeros(2,48)
        graph=torch.jit.trace(wrapper,dummy)
        path=ROOT/"policies"/f"{group}_{seed}.jit"
        graph.save(str(path))
        restored=torch.jit.load(str(path),map_location="cpu").eval()
        with torch.no_grad():
            x=torch.randn(8,48)
            expected=wrapper(x)
            actual=restored(x)
            torch.testing.assert_close(expected,actual)
        receipt.append({"group":group,"seed":seed,"source":str(location),"source_sha256":digest(location),
                        "file":path.name,"sha256":digest(path),"max_abs_difference":float((actual-expected).abs().max())})
    write_json(ROOT/"policies"/("export_smoke.json" if args.smoke else "export_receipt.json"),receipt)


if __name__=="__main__":
    main()


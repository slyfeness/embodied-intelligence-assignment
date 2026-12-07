"""One-command verification of a recorded final model or exported JIT actor."""
import argparse
import json
from pathlib import Path

import torch
import warp

from eval.metrics import summarize
from eval.model import load_actor
from eval.simulation import Simulator
from go1study.project import ROOT, config, digest, load_json, write_json


class JitActor:
    def __init__(self,path):
        self.model=torch.jit.load(str(path),map_location="cuda:0").eval()

    def act_inference(self, observation):
        return self.model(observation["state"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",default="B2",choices=("B0","B1","B2","B3"))
    parser.add_argument("--seed",default=101,type=int)
    parser.add_argument("--scene",default="S2",choices=("S1","S2","S3","S4"))
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    warp.config.kernel_cache_dir=str(ROOT/"cache/warp")
    settings=config()
    if args.smoke:
        from eval.simulation import EvaluationGo1, make_cases
        layout={"amplitude":1.0} if args.scene=="S2" else ({"spawn":[0.,0.],"terrain_scale":1.0} if args.scene=="S3" else {})
        stage=EvaluationGo1(settings,args.scene,1,layout.get("terrain_scale",1.0))
        selected={"layout":layout,"items":make_cases(settings,stage,layout,args.scene,1,settings["evaluation"]["seed"])}
        checkpoint=args.checkpoint or ROOT/"logs/smoke"/args.group/"9001/final.pt"
    else:
        manifest=ROOT/"configs/eval_manifest.json"
        if digest(manifest)!=load_json(ROOT/"results/eval_manifest_receipt.json")["sha256"]:
            raise RuntimeError("Evaluation manifest mismatch")
        frozen=load_json(manifest)
        if (frozen["study_config_sha256"] != digest(ROOT / "configs/study.json") or
                frozen["evaluation_physics"] != load_json(ROOT / "configs/eval_physics.json")):
            raise RuntimeError("Runtime evaluation configuration differs from frozen manifest")
        selected=frozen["scenes"][args.scene]
        candidate=ROOT/"policies"/f"{args.group}_{args.seed}.jit"
        checkpoint=args.checkpoint or (candidate if candidate.exists() else ROOT/"logs/train"/args.group/str(args.seed)/"final.pt")
    model=JitActor(checkpoint) if checkpoint.suffix==".jit" else load_actor(checkpoint)
    cases=selected["items"][:1]
    sim=Simulator(settings,args.scene,cases,selected["layout"].get("terrain_scale",1.0))
    packet, _, timing=sim.simulate(model,horizon=425 if args.smoke else None)
    rows,_=summarize(packet,cases,settings,args.scene,sim.env.dt)
    row={"checkpoint":str(checkpoint),"sha256":digest(checkpoint),"scene":args.scene,**rows[0],**timing}
    print(json.dumps(row,indent=2))
    write_json(ROOT/"results"/f"minimal_{args.group}_{args.seed}_{args.scene}.json",row)


if __name__=="__main__":
    main()


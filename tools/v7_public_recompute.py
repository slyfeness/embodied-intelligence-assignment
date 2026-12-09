"""Verify a fresh public V7 checkout and release assets, then recompute all endpoints."""
import argparse
import csv
import math
import tarfile
from pathlib import Path

import numpy as np

from go1study.project import ROOT, load_json, write_json
from tools import v7_aggregate, v7_capability, v7_progress
from tools.v7_capability import sha


def compare_csv(got,expected):
    with got.open(newline="") as a, expected.open(newline="") as b:
        x,y=list(csv.DictReader(a)),list(csv.DictReader(b))
    assert len(x)==len(y) and len(x)>0,got
    for row,reference in zip(x,y,strict=True):
        assert row.keys()==reference.keys()
        for field,value in row.items():
            if value!=reference[field]:
                try:
                    equal=math.isclose(float(value),float(reference[field]),abs_tol=1e-10,rel_tol=1e-10)
                except ValueError:
                    equal=False
                assert equal,(got,field,value,reference[field])
    return len(x)


def verify_step_traces(source):
    from eval.metrics import first_stable_window
    verified=0
    for unit in sorted((source/"v7/results/paired_replay").glob("**/control_steps.npz")):
        local=unit.parent
        rows=v7_capability.read_rows(local/"episodes.csv")
        cases=load_json(local/"cases.json")
        receipt=load_json(local/"receipt.json")
        dt=receipt["dt"]
        with np.load(unit,allow_pickle=False) as doc:
            packet=doc["packet"]
            steps=doc["steps"]
            target=doc["targets"]
        assert len(rows)==len(cases)==len(steps)==packet.shape[1]==len(target)
        for i,(r,c) in enumerate(zip(rows,cases,strict=True)):
            n=int(steps[i])
            first=packet[:n,i]
            assert n==int(r["steps"]) and np.isfinite(first).all() and np.isnan(packet[n:,i]).all()
            assert list(target[i])==c["command"][:2]
            velocity_error=np.linalg.norm(first[:,3:5]-target[i],axis=1)
            posture=np.max(np.abs(np.rad2deg(first[:,5:7])),axis=1)
            stable=(velocity_error<.2)&(posture<15)
            begin=int(r["push_end_tick"])
            end=begin+round(2/dt)
            tick=first_stable_window(stable,begin,end,round(.5/dt))
            exposed=np.any(np.linalg.norm(first[:,9:12],axis=1)>1e-8)
            assert exposed==v7_capability.boolean(r,"actual_exposed")
            observed=tick if not c["a"] or exposed else None
            assert (int(r["recovered_tick"]) if r["recovered_tick"] else None)==observed
            assert (first[:,13:17]==0).sum()+(first[:,13:17]==1).sum()==4*n
            assert (np.abs(first[:,17:])<=1).all()
            verified+=1
    assert verified==580
    return verified


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("assets",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("commit")
    a=p.parse_args()
    source=a.checkout.resolve()
    assert ROOT!=source
    manifest=load_json(source/"v7/MANIFEST.json")
    for name, item in manifest["files"].items():
        path=source/name
        assert sha(path)==item["sha256"] and path.stat().st_size==item["size"],name
    assert sha(a.assets/"SHA256SUMS.txt")==manifest["release_checksum_file_sha256"]
    for item in manifest["releases"]:
        path=a.assets/item["name"]
        assert sha(path)==item["sha256"] and path.stat().st_size==item["size"]
        import hashlib
        planned={name["path"]:name for name in item["files"]}
        with tarfile.open(path,"r:gz") as tar:
            for member in tar:
                info=planned.pop(member.name)
                with tar.extractfile(member) as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==info["sha256"]
                assert member.isfile() and member.size==info["size"]
            assert not planned
            tar.extractall(ROOT,filter="data")
    a.output.mkdir(parents=True,exist_ok=True)
    measured=source/"v7/results"
    v7_capability.run(source/"v6",a.output/"capability_audit")
    v7_progress.run(source/"v6",a.output/"learnability_analysis")
    for folder in ("controlled_training","paired_replay","shared_initial_probes"):
        destination=a.output/folder
        if not destination.exists():
            destination.symlink_to(measured/folder,target_is_directory=True)
    v7_aggregate.run(a.output,strict=True)
    csv_results={}
    for folder in ("capability_audit","learnability_analysis","summary"):
        for generated in sorted((a.output/folder).glob("*.csv")):
            if generated.name=="source_audit.csv":
                continue
            csv_results[str(generated.relative_to(a.output))]=compare_csv(generated,measured/folder/generated.name)
    assert load_json(a.output/"summary/gates.json")==load_json(measured/"summary/gates.json")
    traces=verify_step_traces(source)
    result=dict(input_commit=a.commit,manifest_files=len(manifest["files"]),verified_release_archives=len(manifest["releases"]),
        archive_bytes=sum(r["size"] for r in manifest["releases"]),verified_control_step_episodes=traces,
        independently_recomputed_csv_rows=csv_results)
    write_json(a.output/"PUBLIC_RECOMPUTE.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()

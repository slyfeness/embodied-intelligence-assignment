"""Package V7 evidence with per-file and release archive hashes."""
import hashlib
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

from go1study.project import ROOT, write_json
from tools.v7_capability import PIN, sha

REPO=ROOT/"repo"
PUBLIC=REPO/"v7"
RELEASE=ROOT/"release"
RESULTS=ROOT/"results"
PATTERNS=(
    rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    rb"github_pat_[A-Za-z0-9_]{40,}",
    rb"gh[pousr]_[A-Za-z0-9]{30,}",
    rb"(?:AKIA|ASIA)[0-9A-Z]{16}",
    rb"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{30,}",
)


def secret_check(path):
    contents=path.read_bytes()
    if any(re.search(p,contents) for p in PATTERNS):
        raise ValueError(f"Credential-shaped material: {path}")


def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args],text=True).strip()


def release_bundle(name,paths):
    final=RELEASE/name
    with tarfile.open(final,"w:gz",compresslevel=4) as f:
        for original, relative in paths:
            secret_check(original)
            f.add(original,arcname=relative,recursive=False)
    with tarfile.open(final,"r:gz") as f:
        by_name={relative:source for source,relative in paths}
        assert len(by_name)==len(paths)
        for member in f:
            source=by_name.pop(member.name)
            assert member.isfile() and member.size==source.stat().st_size
            with f.extractfile(member) as reader:
                assert hashlib.file_digest(reader,"sha256").hexdigest()==sha(source)
        assert not by_name
    return {"name":name,"sha256":sha(final),"size":final.stat().st_size,
            "files":[{"path":relative,"sha256":sha(original),"size":original.stat().st_size}
                     for original,relative in paths]}


def main():
    assert git("merge-base",PIN,"HEAD")==PIN
    allowed=("capability_audit","paired_replay","learnability_analysis","shared_initial_probes",
             "controlled_training","development_qualification","summary","smoke_regression")
    for name in allowed:
        shutil.copytree(RESULTS/name,PUBLIC/"results"/name,dirs_exist_ok=True)
    for p in (REPO/"configs").glob("v7*.json"):
        shutil.copy2(p,PUBLIC/"configs"/p.name)
    for p in (ROOT/"logs").glob("tests-*.log"):
        if "OK\n" in p.read_text():
            shutil.copy2(p,PUBLIC/"tests"/"unit_tests.log")
    timings=PUBLIC/"results/summary/dispatch"
    for queue in sorted((ROOT/"logs/queues").glob("V7_*")):
        if not queue.is_dir():
            continue
        target=timings/queue.name
        target.mkdir(parents=True,exist_ok=True)
        for name in ("events.jsonl","receipt.json","gpu.csv"):
            source=queue/name
            if source.is_file():
                shutil.copy2(source,target/name)
    RELEASE.mkdir(exist_ok=True)
    releases=[]
    for folder in sorted((RESULTS/"controlled_training").iterdir()):
        arm,seed=folder.name.split("_")
        training=ROOT/"logs/diagnostic"/folder.name/seed
        files=[]
        for filename in ("receipt.json","initialization.json","effective_configuration.json","configuration.json","control.json",
                         "ppo_updates.jsonl","ppo_correctness.json","episodes.jsonl.gz","right_censored.json",
                         "sampling_decisions.json","sampling_timeline.jsonl","course_updates.jsonl",
                         "update_0000.pt","update_0100.pt","update_0250.pt","rollout_0100_sample.npz","rollout_0250_sample.npz"):
            path=training/filename
            assert path.is_file(),path
            files.append((path,str(path.relative_to(ROOT))))
            if path.suffix==".json" or path.name in ("ppo_updates.jsonl","sampling_timeline.jsonl","course_updates.jsonl"):
                out=PUBLIC/"results/controlled_training"/folder.name/"training"
                out.mkdir(exist_ok=True)
                shutil.copy2(path,out/filename)
        alert=training/"numerical_anomaly.json"
        if alert.exists():
            files.append((alert,str(alert.relative_to(ROOT))))
            shutil.copy2(alert,PUBLIC/"results/controlled_training"/folder.name/"training"/alert.name)
        releases.append(release_bundle(f"go1-v7-{arm.lower()}-{seed}.tar.gz",files))
    base_sources=[]
    for receipt in (RESULTS/"development_qualification").glob("*/receipt.json"):
        import json
        doc=json.loads(receipt.read_text())
        source=Path(doc["checkpoint"])
        assert sha(source)==doc["checkpoint_sha256"]
        if int(receipt.parent.name) in (9021,9022):
            base_sources.append((source,f"base/{receipt.parent.name}/final.pt"))
    if base_sources:
        releases.append(release_bundle("go1-v7-historical-dev-starts.tar.gz",base_sources))
    checksums="".join(f"{row['sha256']}  {row['name']}\n" for row in releases)
    (RELEASE/"SHA256SUMS.txt").write_text(checksums)
    files={}
    for root in (PUBLIC,REPO/"configs",REPO/"tools",REPO/"go1study",REPO/"tests"):
        for p in sorted(root.rglob("*") if root==PUBLIC else root.iterdir()):
            if not p.is_file() or p.name in ("MANIFEST.json","SHA256SUMS.txt"):
                continue
            if root!=PUBLIC and not (p.name.startswith("v7") or p.name in
               ("test_v7.py","capability_sampler.py","environment.py","rootcause_updates.py")):
                continue
            if p.stat().st_size>=100*1024*1024:
                raise ValueError(f"GitHub size limit: {p}")
            secret_check(p)
            files[str(p.relative_to(REPO))]={"sha256":sha(p),"size":p.stat().st_size}
    write_json(PUBLIC/"MANIFEST.json",dict(baseline_commit=PIN,
         baseline_tree="529402539240cf03dff9487a8e61146bdf197241",
         historical_receipt_v6_manifest_sha256=sha(REPO/"v6/MANIFEST.json"),
         files=files,releases=releases,release_checksum_file_sha256=sha(RELEASE/"SHA256SUMS.txt"),
         secret_scan_matches=0))
    (PUBLIC/"SHA256SUMS.txt").write_text("".join(f"{x['sha256']}  {name}\n" for name,x in sorted(files.items())))
    print("Prepared",len(files),"Git files",len(releases),"validated release archives",flush=True)


if __name__=="__main__":
    main()

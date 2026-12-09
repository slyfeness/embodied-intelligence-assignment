"""Freeze development evaluation and run one shared initial challenge probe per BASE."""
import argparse
import csv
from pathlib import Path

import numpy as np

from go1study.capability_sampler import no_force_plan, speed_plan
from go1study.learnability import sampling_plan
from go1study.project import ROOT, config, load_json, write_json
from tools.v7_capability import SEEDS, boolean, read_rows, sha, write_rows

V6=ROOT.parent/"v6-20261209"
DEV=(9021,9022)
SETTINGS=ROOT/"configs"
OUT=ROOT/"results"


def checkpoint(seed):
    older=(ROOT.parent/"v2-20261207/logs/dev/track2_base850_half_lr" if seed in DEV else V6/"logs/base")
    ck=older/str(seed)/"final.pt"
    if sha(ck)!=load_json(ck.parent/"receipt.json")["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch for {seed}")
    return ck


def freeze():
    from eval.evaluate import manifest_for
    path=SETTINGS/"v7_development_manifest.json"
    if path.exists():
        assert load_json(path)["seed"]==716003
        return
    spec=load_json(SETTINGS/"v2.json")|{"cases_per_cell":20,"amplitudes":[0.,.6,1.5,3.,4.5,6.]}
    settings=config()|{"sim_impl":"jax"}
    doc=manifest_for(716003,settings,spec)
    doc.pop("rough")
    doc.pop("ood")
    doc.update(cohort="V7 development only",study_sha256=sha(SETTINGS/"study.json"))
    write_json(path,doc)


def select():
    root=OUT/"development_qualification"
    cases_sha=sha(SETTINGS/"v7_development_manifest.json")
    candidates=[]
    for seed in (*DEV,*SEEDS):
        run=root/str(seed)
        receipt=load_json(run/"receipt.json")
        ck=checkpoint(seed)
        assert receipt["checkpoint_sha256"]==sha(ck)
        assert all(sha(run/k)==v for k,v in receipt["sha256"].items())
        rows=read_rows(run/"episodes.csv")
        rate=[np.mean([boolean(r,"virtual_stable") and boolean(r,"survived")
              for r in rows if int(r["speed_bin"])==b]) for b in range(3)]
        gap=float(np.mean(rate[:2])-rate[2])
        candidates.append(dict(seed=seed,checkpoint=str(ck),checkpoint_sha256=receipt["checkpoint_sha256"],
               evaluation_sha256=cases_sha,episode_sha256=receipt["sha256"]["episodes.csv"],strict=rate,gap=gap,
               selected_for_bottleneck=gap>=.2))
    fallback=[r for r in candidates if r["seed"] in SEEDS and r["selected_for_bottleneck"]]
    chosen=[]
    for r in candidates[:2]:
        if r["selected_for_bottleneck"]:
            chosen.append(r)
        elif fallback:
            chosen.append(fallback.pop(0))
        else:
            chosen.append(r)
    assert len({x["seed"] for x in chosen})==2
    write_json(SETTINGS/"v7_controls.json",dict(seeds=[r["seed"] for r in chosen],selected=chosen,
        all_qualification=candidates,selection_rule="DEV then V6 BASE by locked seed order at gap ≥ .20",
        development_manifest_sha256=cases_sha))
    print("Development qualification",[(r["seed"],r["strict"]) for r in chosen],flush=True)


def probe(seed,smoke=False):
    from tools.v6_probe import run_probe
    spec=load_json(SETTINGS/"v6.json")
    root=OUT/("shared_initial_probe_smoke" if smoke else "shared_initial_probes")/str(seed)
    frozen=root/"frozen.json"
    ck=checkpoint(seed)
    if frozen.exists():
        doc=load_json(frozen)
        assert doc["checkpoint_sha256"]==sha(ck)
        assert doc["episode_sha256"]==sha(root/"episodes.csv") and doc["case_sha256"]==sha(root/"cases.json")
        return
    # Reuse native V6 probe physics with V7 development seeds and GPU isolation.
    receipt=run_probe(ck,seed,0,target=root,smoke=smoke,seed_base=716002)
    q=sampling_plan(receipt["counts"],receipt["n"],spec["exploration"])
    assert receipt["policy_sha256"]==sha(ck) and receipt["optimizer_steps"]==0
    write_json(frozen,q|dict(seed=seed,checkpoint_sha256=receipt["policy_sha256"],
        model_and_normalizers=receipt["model_and_normalizers"],episode_sha256=receipt["episodes_sha256"],
        case_sha256=receipt["case_sha256"],counts=receipt["counts"],n=receipt["n"],probe_seed_base=716002))


def plan(arms,smoke=False):
    lock=load_json(SETTINGS/"v7_controls.json")
    if smoke:
        arms=("C0","D1","D2","A1","A2")
    checks=[0,1,2] if smoke else [0,100,250]
    cases = {}
    candidates=lock["selected"]
    if smoke:
        ck=checkpoint(11066)
        candidates=[dict(seed=11066,checkpoint=str(ck),checkpoint_sha256=sha(ck),strict=[1.,.9,.4])]
    for dev in candidates:
        seed=dev["seed"]
        evidence=OUT/("shared_initial_probe_smoke" if smoke else "shared_initial_probes")/str(seed)/"frozen.json"
        frozen=load_json(evidence)
        assert frozen["checkpoint_sha256"]==dev["checkpoint_sha256"]
        for arm in arms:
            label=f"{'smoke_' if smoke else ''}{arm}_{seed}"
            w=speed_plan(dev["strict"]) if arm in ("A1","A2") else np.full(3,1/3)
            no_force=no_force_plan(w,int(np.argmin(dev["strict"]))) if arm=="A2" else np.full(3,.3)
            cases[label]=dict(seed=seed,group=arm,may_push=arm!="C0",updates=checks[-1],epochs=5,learning_rate=3e-5,
                 environments=128 if smoke else 4096,smoke=smoke,source=dev["checkpoint"],
                 source_sha256=dev["checkpoint_sha256"],shared_probe=str(evidence.relative_to(ROOT)),
                 shared_probe_sha256=sha(evidence),speed_probabilities=w.tolist(),conditional_no_force=no_force.tolist(),
                 set_probs=arm in ("A1","A2"))
    path=SETTINGS/("v7_smoke_plan.json" if smoke else
                   ("v7_train_plan.json" if set(arms)=={"C0","B1","D0","D1"} else "v7_"+"_".join(arms)+"_plan.json"))
    doc=dict(study_version="v7",cohort="dev",checks=checks,updates=checks[-1],course_sha256=sha(SETTINGS/"v5_course_locked.json"),
             development_manifest_sha256=lock["development_manifest_sha256"],runs=cases)
    if path.exists():
        assert load_json(path)==doc
    else:
        write_json(path,doc)
    print(path,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","select","probe","plan"))
    p.add_argument("--seed",type=int)
    p.add_argument("--arms",nargs="+",default=["C0","B1","D0","D1"])
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.phase=="freeze":
        freeze()
    elif a.phase=="select":
        select()
    elif a.phase=="probe":
        probe(a.seed,a.smoke)
    else:
        plan(a.arms,a.smoke)


if __name__=="__main__":
    main()

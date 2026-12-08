"""Use the checked V4 evaluator on V5's independently frozen case cohorts."""
import argparse

from eval.evaluate import manifest_for
from go1study.project import ROOT, config, digest, load_json, write_json
from tools import v4_eval

V5=ROOT/"configs/v5.json"


def freeze():
    own=load_json(V5)
    settings=config()|{"sim_impl":"jax"}
    v4=load_json(v4_eval.SPEC)
    spec=load_json(ROOT/"configs/v2.json")|{"cases_per_cell":v4["per_cell"],"amplitudes":v4["amplitudes"]}
    signatures={}
    for name,key in (("dev","development"),("base","base"),("formal","formal")):
        seed=own["eval_seeds"][key]
        path=ROOT/"configs"/f"v5_{name}_manifest.json"
        if not path.exists():
            doc=manifest_for(seed,settings,spec)
            doc.update(v5_spec_sha256=digest(V5),study_sha256=digest(ROOT/"configs/study.json"),cohort=name)
            if name=="base":
                doc["flat"]["cases"]=[case for case in doc["flat"]["cases"] if case["a"]==0]
            if name!="formal":
                doc.pop("rough")
                doc.pop("ood")
            write_json(path,doc)
        doc=load_json(path)
        assert doc["v5_spec_sha256"]==digest(V5) and doc["seed"]==seed
        counts={k:len(doc[k]["cases"]) for k in v4_eval.SCENARIOS if k in doc}
        assert counts==({"flat":60} if name=="base" else {"flat":360} if name=="dev" else v4["formal_case_budget"])
        signatures[name]={"path":path.name,"sha256":digest(path),"counts":counts}
    target=ROOT/"results/v5_manifests.json"
    if target.exists():
        assert load_json(target)==signatures
    else:
        write_json(target,signatures)


def case_path(cohort):
    ref=load_json(ROOT/"results/v5_manifests.json")[cohort]
    path=ROOT/"configs"/ref["path"]
    assert digest(path)==ref["sha256"]
    return path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--cohort",choices=("dev","base","formal"))
    ap.add_argument("--label")
    ap.add_argument("--seed",type=int)
    ap.add_argument("--scenario",choices=v4_eval.SCENARIOS,default="flat")
    ap.add_argument("--extras",action="store_true")
    ap.add_argument("--trace",action="store_true")
    a=ap.parse_args()
    a.repeat=None
    if a.freeze:
        freeze()
        return
    if a.cohort=="formal":
        assert load_json(ROOT/"results/v5_mechanism_gate.json")["passed"]
        terminal=load_json(ROOT/"results/v5_formal_terminal.json")
        assert any(x["label"]==a.label and x["seed"]==a.seed and x["evaluable"] for x in terminal["records"])
    v4_eval.run(a,namespace="v5",frozen_cases=case_path(a.cohort))


if __name__=="__main__":
    main()

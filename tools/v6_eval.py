"""Retain the V5 physical evaluator and freeze independent V6 case cohorts."""
import argparse

from eval.evaluate import manifest_for
from go1study.project import ROOT,config,digest,load_json,write_json
from tools import v4_eval

SPEC=ROOT/"configs/v6.json"


def freeze():
    own=load_json(SPEC)
    old=load_json(v4_eval.SPEC)
    settings=config()|{"sim_impl":"jax"}
    recipe=load_json(ROOT/"configs/v2.json")|{"cases_per_cell":old["per_cell"],"amplitudes":old["amplitudes"]}
    results={}
    for cohort,seed in own["evaluation_seeds"].items():
        path=ROOT/"configs"/f"v6_{cohort}_manifest.json"
        doc=manifest_for(seed,settings,recipe)
        doc.update(v6_spec_sha256=digest(SPEC),cohort=cohort)
        if cohort=="base":
            doc["flat"]["cases"]=[case for case in doc["flat"]["cases"] if case["a"]==0]
        if cohort!="formal":
            doc.pop("rough")
            doc.pop("ood")
        case_counts={mode:len(doc[mode]["cases"]) for mode in v4_eval.SCENARIOS if mode in doc}
        assert case_counts==({"flat":60} if cohort=="base" else {"flat":360} if cohort=="dev" else old["formal_case_budget"])
        if path.exists():
            assert load_json(path)==doc
        else:
            write_json(path,doc)
        results[cohort]={"path":path.name,"sha256":digest(path),"seed":seed,"counts":case_counts}
    write_json(ROOT/"results/v6_manifests.json",results)


def case_path(cohort):
    meta=load_json(ROOT/"results/v6_manifests.json")[cohort]
    file=ROOT/"configs"/meta["path"]
    assert digest(file)==meta["sha256"]
    return file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=("dev","base","formal"),required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--scenario",choices=v4_eval.SCENARIOS,default="flat")
    p.add_argument("--extras",action="store_true")
    p.add_argument("--trace",action="store_true")
    a=p.parse_args()
    a.repeat=None
    if a.cohort=="formal":
        terminal=load_json(ROOT/"results/v6_formal_terminal.json")
        assert any(r["label"]==a.label and r["seed"]==a.seed and r["evaluable"] for r in terminal["records"])
    spec=load_json(SPEC)
    v4_eval.run(a,namespace="v6",frozen_cases=case_path(a.cohort),
                budget_overrides={k:spec[k] for k in ("checkpoints","dev_force_checkpoints")})


if __name__=="__main__":
    main()

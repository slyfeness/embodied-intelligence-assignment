"""Schedule the paired long development experiments on the resident allocation."""
from argparse import ArgumentParser

from go1study.project import ROOT, load_json
from tools.v2_grid import run_grid


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="v4_dev_lr30.json")
    parser.add_argument("--eval", action="store_true")
    args=parser.parse_args()
    plan=load_json(ROOT/"configs"/args.plan)
    assert plan["cohort"]=="development"
    if args.eval:
        target="tools.v4_eval"
        jobs=[(label,target,["--cohort","dev","--label",label,"--seed",str(row["seed"])])
              for label,row in plan["runs"].items()]
        label,row=next(iter(plan["runs"].items()))
        jobs.append((label+"-repeat",target,["--cohort","dev","--label",label,"--seed",str(row["seed"]),"--repeat","b"]))
    else:
        inputs=load_json(ROOT/"results/input_qualification.json")
        assert set(inputs["dev_inputs"])=={"9021","9022"}
        jobs=[(label,"go1study.rootcause_updates",["--label",label,"--v4-plan",args.plan]) for label in plan["runs"]]
    suffix="eval" if args.eval else "train"
    run_grid(f"V4-{args.plan.removesuffix('.json')}-{suffix}",jobs,slots=1)


if __name__=="__main__":
    main()

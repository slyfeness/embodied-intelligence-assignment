"""Independent standard-library replay of published strong AUC or development evidence."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_text())


def counts(path):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    return rows


def integrate(rows, amplitudes, field):
    rates={}
    for band in range(3):
        for amp in amplitudes:
            cell=[r for r in rows if int(r["speed_bin"])==band and float(r["push_amplitude_a"])==amp]
            assert len(cell)==20
            rates[band,amp]=sum(r[field]=="True" for r in cell)/len(cell)
    areas=[]
    for band in range(3):
        numerator=sum((y-x)*(rates[band,x]+rates[band,y])/2 for x,y in zip(amplitudes,amplitudes[1:]))
        areas.append(numerator/(amplitudes[-1]-amplitudes[0]))
    return mean(areas)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    public=args.root
    spec=load(public/"configs/v4.json")
    data=public/"results"
    files=[]
    derived=[]
    summary=data/"v4/summary/primary_comparison.json"
    if summary.exists():
        primary=load(summary)
        for seed in primary["seeds"]:
            arms={}
            for group in ("B1","B2"):
                lab=f"{group}_{seed}"
                path=data/"v4/formal"/lab/str(seed)/"1000_flat.csv"
                rows=counts(path)
                assert len(rows)==360
                arms[group]=integrate(rows,spec["primary_amplitudes"],"recovered_and_survived")
                files.append(path)
            derived.append({"seed":seed,**arms,"B2_minus_B1":arms["B2"]-arms["B1"]})
        delta=[x["B2_minus_B1"] for x in derived]
        assert all(abs(x-y)<1e-12 for x,y in zip(delta,primary["seed_scores"]))
        assert abs(mean(delta)-primary["mean"])<1e-12
        endpoint="formal strong recovery and survival AUC"
    else:
        for pth in sorted(data.glob("v4_dev_*_gate.json")):
            verified=load(pth)
            for run in verified["runs"]:
                values=[]
                for update in (0,spec["stage2_updates"]):
                    path=data/"v4/dev"/run["label"]/str(run["seed"])/f"{update:04d}_flat.csv"
                    rows=counts(path)
                    assert len(rows)==360
                    values.append(integrate(rows,spec["amplitudes"][1:],"recovered"))
                    files.append(path)
                diff=values[1]-values[0]
                assert abs(diff-run["recovery_auc_delta"])<1e-12
                derived.append({"label":run["label"],"initial":values[0],"final":values[1],"delta":diff})
        assert derived
        endpoint="development full positive-amplitude recovery AUC"
    args.output.write_text(json.dumps({"endpoint":endpoint,"checked_episode_rows":len(files)*360,
                                     "source_files":[str(x.relative_to(public)) for x in files],
                                     "verified":derived},indent=2)+"\n")


if __name__=="__main__":
    main()

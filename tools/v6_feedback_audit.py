"""Reconstruct accepted and eventually observed V5 feedback by episode start."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import astuple, dataclass, fields
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

SEEDS = (9666, 9777, 9888, 9999, 10001, 10002)
STRIDE = 24


@dataclass(frozen=True)
class Decision:
    update: int
    version: int
    previous: tuple
    current: tuple


@dataclass(frozen=True)
class Episode:
    env: int
    start: int
    end: int
    version: int
    active: int
    band: int
    amplitude: float
    cap: float
    planned: bool
    success: bool
    included: bool

    @property
    def frontier(self):
        return self.planned and self.amplitude >= .8 * self.cap


def tally(decision, episodes):
    groups = {k: ([0]*3, [0]*3) for k in ("accepted", "later")}
    boundary = decision.update * STRIDE
    for e in episodes:
        if e.version != decision.version or e.start > boundary or not e.frontier:
            continue
        if e.end <= boundary:
            assert e.included
            name = "accepted"
        else:
            assert not e.included
            name = "later"
        n, k = groups[name]
        n[e.band] += 1
        k[e.band] += e.success
    return groups


def next_caps(previous, rates, mode):
    scores = [mean(rates)] * 3 if mode == "global" else rates
    return [round(min(6., max(.3, v + (.3 if p >= .8 else -.3 if p < .6 else 0))), 6)
            for v, p in zip(previous, scores, strict=True)]


def right_censor(last_completion, versions, end):
    assert all(0 <= step <= end and end-step < 1000 for step in last_completion.values())
    return {env: (step, versions[max(0, (step-1)//STRIDE)])
            for env, step in last_completion.items()}


def write_csv(path, rows):
    assert rows
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def close(x, y):
    return all(abs(a-b)<2e-6 for a,b in zip(x,y,strict=True))


def project(source, schedules, dest):
    starts = dict.fromkeys(range(4096), 0)
    versions = [r["version"] for r in schedules]
    rows = 0
    with gzip.open(source, "rt") as stream, gzip.open(dest, "wt", compresslevel=3, newline="") as out:
        w = csv.writer(out)
        w.writerow([f.name for f in fields(Episode)])
        for line in stream:
            r = json.loads(line)
            end, step, env = r["control_step"], r["steps"], r["env"]
            assert step > 0 and end <= 1000*STRIDE and starts[env] == end-step
            starts[env] = end
            update = (end-1)//STRIDE
            assert r["iteration"] == update+1
            episode = Episode(env, end-step, end, r["episode_version"], r["active_version_at_completion"],
                              r["speed_bin"], r["amplitude"], r["cap_at_episode_start"], r["planned_push"],
                              r["course_success"], r["feedback_included"])
            assigned = max(0,(episode.start-1)//STRIDE)
            assert versions[assigned]==episode.version and versions[update]==episode.active
            assert abs(schedules[assigned]["caps"][episode.band]-episode.cap)<2e-6
            assert episode.included==(episode.frontier and episode.version==episode.active)
            if episode.frontier:
                w.writerow(astuple(episode))
            rows += 1
    return starts, rows


def load_inputs(folder):
    schedules = [json.loads(line) for line in (folder/"schedule.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in schedules] == list(range(1001))
    metadata = json.loads((folder/"input.json").read_text())
    assert sha(folder/"frontier_episodes.csv.gz") == metadata["projected_sha256"]
    assert sha(folder/"schedule.jsonl") == metadata["sources"]["course_updates"]["sha256"]
    data = defaultdict(list)
    with gzip.open(folder/"frontier_episodes.csv.gz", "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            e = Episode(*(int(r[k]) for k in ("env","start","end","version","active","band")),
                        *(float(r[k]) for k in ("amplitude","cap")),
                        *(r[k]=="True" for k in ("planned","success","included")))
            assert e.frontier
            assert e.active == schedules[(e.end-1)//STRIDE]["version"]
            assert e.version == schedules[max(0,(e.start-1)//STRIDE)]["version"]
            assert e.included == (e.version == e.active)
            data[e.version].append(e)
    censor = right_censor({int(k):v for k,v in metadata["last_completion"].items()},
                          [r["version"] for r in schedules], schedules[-1]["iteration"]*STRIDE)
    return schedules, data, censor


def analyze(arm, seed, folder):
    schedules, by_version, censor = load_inputs(folder)
    by_decision, expired, examples = [], [], {}
    checkpoint_expirations = defaultdict(Counter)
    for version, entries in sorted(by_version.items()):
        for band in range(3):
            rows = [e for e in entries if e.band==band and not e.included]
            expired.append(dict(arm=arm, seed=seed, version=version, band=band, expired=len(rows),
                                successes=sum(e.success for e in rows),
                                success_rate=mean(e.success for e in rows) if rows else None))
            for e in rows:
                checkpoint_expirations[(e.end-1)//(25*STRIDE)+1][band] += 1
    for item in schedules[1:]:
        record = item["decision"]
        if record is None:
            continue
        update = item["iteration"]
        version = record["previous_version"]
        entries = by_version[version]
        accepted = [e for e in entries if e.included and e.end<=update*STRIDE]
        accept_count = [sum(e.band==b for e in accepted) for b in range(3)]
        accept_suc = [sum(e.band==b and e.success for e in accepted) for b in range(3)]
        assert accept_count == record["seen"] and accept_suc == record["successes"], (arm,seed,update)
        assert [checkpoint_expirations[update//25][b] for b in range(3)] == item["expired_frontier_since_last_check"]
        if record["current_version"] == version:
            assert min(accept_count)<32
            continue
        assert record["current_version"]==version+1 and min(accept_count)>=32
        case = Decision(update,version,tuple(record["previous"]),tuple(record["current"]))
        counts = tally(case, entries)
        assert counts["accepted"] == (accept_count,accept_suc)
        late_n,late_s = counts["later"]
        known_n = [x+y for x,y in zip(accept_count,late_n,strict=True)]
        known_s = [x+y for x,y in zip(accept_suc,late_s,strict=True)]
        actual = [k/n for n,k in zip(accept_count,accept_suc,strict=True)]
        complete = [k/n for n,k in zip(known_n,known_s,strict=True)]
        assert close(actual,record["rates"])
        mode = "global" if arm=="B1" else "speed"
        assert close(next_caps(case.previous,actual,mode), case.current), (arm,seed,update)
        alternate = next_caps(case.previous,complete,mode)
        relevant_actual = [mean(actual)] if mode=="global" else actual
        relevant_complete = [mean(complete)] if mode=="global" else complete
        unknown = sum(s<=update*STRIDE and v==version for s,v in censor.values())
        crossed = any((a<q)!=(c<q) for a,c in zip(relevant_actual,relevant_complete,strict=True) for q in (.6,.8))
        changed = not close(alternate,case.current)
        row = dict(arm=arm, seed=seed, update=update, version=version,
                   accepted_counts=accept_count, accepted_success=accept_suc, accepted_rates=actual,
                   later_counts=late_n, later_success=late_s, full_observed_counts=known_n,
                   full_observed_successes=known_s, full_observed_rates=complete,
                   complete_minus_accepted=[b-a for a,b in zip(actual,complete,strict=True)],
                   complete_minus_accepted_equal_band=mean(complete)-mean(actual),
                   max_absolute_relevant_delta=max(abs(b-a) for a,b in zip(relevant_actual,relevant_complete,strict=True)),
                   right_censored_possible_frontier=unknown, crossed_threshold=crossed,
                   applied_previous=case.previous, applied_next=case.current,
                   retrospective_next=alternate, changes_applied_cap=changed,
                   gate_case=changed and crossed and unknown==0)
        by_decision.append(row)
        examples[update] = [e for e in entries if e.start<=update*STRIDE]
    return by_decision, expired, examples, censor


def run(results, source=None):
    results.mkdir(parents=True, exist_ok=True)
    out_decisions, out_expired, seeds_out = [], [], []
    for seed in SEEDS:
        for arm in ("B1","B2"):
            label=f"{arm}_{seed}"
            folder=results/"sources"/label
            if source:
                folder.mkdir(parents=True, exist_ok=True)
                original=source/"logs/diagnostic"/label/str(seed)
                updates=original/"course_updates.jsonl"
                episodes=original/"episodes.jsonl.gz"
                (folder/"schedule.jsonl").write_bytes(updates.read_bytes())
                rows = [json.loads(line) for line in updates.read_text().splitlines()]
                assert len(rows)==1001
                starts,count=project(episodes,rows,folder/"frontier_episodes.csv.gz")
                evidence={"course_updates":updates,"episodes":episodes,"receipt":original/"receipt.json"}
                (folder/"input.json").write_text(json.dumps(
                    {"sources":{k:{"path":str(p.relative_to(source)),"sha256":sha(p)} for k,p in evidence.items()},
                     "last_completion":starts,"completed_episodes":count,
                     "projected_sha256":sha(folder/"frontier_episodes.csv.gz")},indent=2)+"\n")
            decisions,expired,examples,censor=analyze(arm,seed,folder)
            out_decisions += decisions
            out_expired += expired
            changed = [row for row in decisions if row["gate_case"]]
            seeds_out.append(dict(seed=seed,arm=arm, decisions=len(decisions),
                                  threshold_crossings=sum(r["crossed_threshold"] for r in decisions),
                                  changed_cap_uncensored=len(changed), affected_updates=[r["update"] for r in changed],
                                  censored_decisions=sum(r["right_censored_possible_frontier"]>0 for r in decisions),
                                  mean_delta=mean(r["complete_minus_accepted_equal_band"] for r in decisions),
                                  expired=sum(row["expired"] for row in expired),
                                  expired_successes=sum(row["successes"] for row in expired),
                                  right_censored_episodes=len(censor)))
            chosen=max(changed or decisions,key=lambda row: row["max_absolute_relevant_delta"])
            dest=folder/"example.json"
            if source:
                dest.write_text(json.dumps(chosen|{"episode_columns":[f.name for f in fields(Episode)],
                                                   "episodes":[astuple(e) for e in examples[chosen["update"]]]},
                                           indent=2)+"\n")
            print(label,len(decisions),len(changed),flush=True)
    output_by_seed=Counter()
    for e in seeds_out:
        output_by_seed[e["seed"]] += e["changed_cap_uncensored"]
    triggered_seeds=sorted(seed for seed,n in output_by_seed.items() if n>=2)
    info=dict(b1p_required=len(triggered_seeds)>=2, triggered_seeds=triggered_seeds,
              qualifying_decisions=sum(r["gate_case"] for r in out_decisions),
              changed_in_any_observed=sum(r["changes_applied_cap"] for r in out_decisions),
              censored_decisions=sum(bool(r["right_censored_possible_frontier"]) for r in out_decisions),
              max_absolute_relevant_delta=max(r["max_absolute_relevant_delta"] for r in out_decisions),
              seeds=output_by_seed, runs=len(seeds_out), true_decisions=len(out_decisions),
              note="Retrospective, same-start version cohort. Unobserved right-censored outcomes are not imputed.")
    write_csv(results/"feedback_bias_by_decision.csv",out_decisions)
    write_csv(results/"feedback_bias_by_seed.csv",seeds_out)
    write_csv(results/"expired_feedback.csv",out_expired)
    (results/"audit_gate.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source-v5",type=Path)
    p.add_argument("--results",required=True,type=Path)
    a=p.parse_args()
    run(a.results,a.source_v5)

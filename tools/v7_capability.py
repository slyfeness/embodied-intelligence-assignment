"""Recompute V6 matched motion and recovery directly from source receipts."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

PIN = "734a30f0182369494b3b7cf91021e697c4833644"
SEEDS = (11011, 11022, 11033, 11044, 11055)
GROUPS = ("BASE", "B0", "B1", "B1-P", "D0", "D1", "D2")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_pairs(cases):
    by_episode, by_pair = {}, {}
    for case in cases:
        episode = case["episode"]
        pair = (case["speed_bin"], case["pair_id"])
        amplitude = float(case["a"])
        dose = by_pair.setdefault(pair, {})
        assert episode not in by_episode and amplitude not in dose
        by_episode[episode] = dose[amplitude] = case
    for dose in by_pair.values():
        assert set(dose) == {0., .6, 1.5, 3., 4.5, 6.}
        omit = {"episode", "a"}
        neutral = {k: v for k, v in dose[0].items() if k not in omit}
        assert all({k: v for k, v in case.items() if k not in omit} == neutral for case in dose.values())
    assert len(by_pair) == 60 and Counter(band for band, _ in by_pair) == {0: 20, 1: 20, 2: 20}
    return by_episode, by_pair


def boolean(row, key):
    value = row[key]
    assert value in ("True", "False"), (key, value)
    return value == "True"


def matched(before, after):
    y0 = boolean(before, "virtual_stable") and boolean(before, "survived")
    ya = boolean(after, "recovered") and boolean(after, "survived")
    assert ya == boolean(after, "recovered_and_survived")
    return int(y0), int(ya)


def mean_field(records, name):
    v = [float(r[name]) for r in records if r[name] != ""]
    return np.mean(v) if v else None


def run(source, out, checkpoint_root=None):
    manifest = source / "configs/v6_formal_manifest.json"
    manifest_sha = sha(manifest)
    assert manifest_sha == read_json(source / "results/v6_manifests.json")["formal"]["sha256"]
    cases = read_json(manifest)["flat"]["cases"]
    by_episode, groups = check_pairs(cases)
    models = {(int(x["seed"]), x["group"]): x for x in read_rows(source / "results/summary/models.csv")}
    assert set(models) == {(seed, group) for seed in SEEDS for group in GROUPS}
    out.mkdir(parents=True, exist_ok=True)
    pairs, profiles, failures, tracking, provenance, matched_rows = [], [], [], [], [], []
    for (seed, group), expected in sorted(models.items()):
        label = "BASE" if group == "BASE" else f"{group}_{seed}"
        update = 850 if group == "BASE" else 1000
        csv_path = source / "results/formal" / label / str(seed) / f"{update:04d}_flat.csv"
        receipt = read_json(csv_path.with_suffix(".json"))
        assert receipt["manifest_sha256"] == manifest_sha
        assert sha(csv_path) == receipt["rows_sha256"] == expected["flat_rows_sha256"]
        if checkpoint_root:
            ck = ((checkpoint_root / "base" / str(seed) / "final.pt") if group == "BASE" else
                  (checkpoint_root / "diagnostic" / label / str(seed) / "update_1000.pt"))
            assert sha(ck) == receipt["checkpoint_sha256"], ck
        rows = read_rows(csv_path)
        assert len(rows) == len(by_episode) == receipt["rows"] == 360
        indexed = {}
        for row in rows:
            episode = int(row["episode"])
            case = by_episode[episode]
            assert episode not in indexed
            assert row["pair_id"] == case["pair_id"] and int(row["speed_bin"]) == case["speed_bin"]
            assert float(row["vx"]) == case["command"][0] and float(row["push_amplitude_a"]) == case["a"]
            assert float(row["direction_y"]) == case["direction"][1] and int(row["push_start_tick"]) == case["start_step"]
            assert int(row["push_end_tick"]) == case["start_step"] + round(case["duration"] / receipt["dt"]) + 1
            assert boolean(row, "scheduled_push") == (case["a"] > 0)
            assert (float(row["planned_push_duration_s"]) == case["duration"] if case["a"] else
                    not boolean(row, "actual_exposed") and float(row["force_peak_n"]) == 0)
            indexed[episode] = row
        provenance.append(dict(group=group, seed=seed, rows=len(rows), episode_csv=str(csv_path.relative_to(source)),
                               checkpoint_sha256=receipt["checkpoint_sha256"], model_bytes_verified=bool(checkpoint_root),
                               manifest_sha256=manifest_sha, csv_sha256=receipt["rows_sha256"]))
        for band in range(3):
            cells = [v for (b, _), v in sorted(groups.items()) if b == band]
            base = [indexed[v[0]["episode"]] for v in cells]
            base_y = sum(boolean(r,"virtual_stable") and boolean(r,"survived") for r in base)
            root = dict(seed=seed, group=group, speed_bin=band, vx=float(base[0]["vx"]))
            rates = {}
            for a in sorted(cells[0]):
                data = [indexed[v[a]["episode"]] for v in cells]
                failure = dict(root, amplitude=a, n=len(data),
                    failed_before_push=sum(boolean(r,"failed_before_push") for r in data) if a else
                    sum(not boolean(r,"survived") and int(r["steps"]) <= int(r["push_start_tick"]) for r in data),
                    pre_window_failed=sum(not boolean(r,"pre_push_stable") for r in data),
                    survived_no_window=sum(boolean(r,"survived") and not boolean(r,"recovered" if a else "virtual_stable") for r in data),
                    window_passed_later_fall=sum(boolean(r,"recovered" if a else "virtual_stable") and not boolean(r,"survived") for r in data),
                    numerical=sum(boolean(r,"numerical_failure_before_valid_end") for r in data),
                    velocity_vs_attitude="requires_control_step_trace",
                    exposed=sum(boolean(r,"actual_exposed") for r in data))
                failures.append(failure)
                tracking.append(dict(root, amplitude=a, n=len(data),
                    **{key: mean_field(data,key) for key in ("survival_rmse", "fixed_horizon_rmse", "mean_forward_speed",
                    "roll_rms_deg","pitch_rms_deg","tracking_reward_full_horizon","post_push_fixed_window_rmse")}))
                if a == 0:
                    continue
                m = Counter()
                for x, y in zip(base, data, strict=True):
                    y0, ya = matched(x, y)
                    m[y0, ya] += 1
                    matched_rows.append(dict(root, amplitude=a, pair_id=x["pair_id"], no_push_episode=x["episode"],
                        push_episode=y["episode"], y0=y0, ya=ya, actual_force=boolean(y,"actual_exposed")))
                n = len(data)
                y_a = (m[1,1] + m[0,1])/n
                rates[a] = y_a
                drop = (m[1,0] - m[0,1])/n
                assert abs(drop-(base_y/n-y_a)) < 1e-12
                pairs.append(dict(root, amplitude=a, n=n, both_pass=m[1,1], loss=m[1,0], reverse=m[0,1],
                     both_fail=m[0,0], strict_no_push=base_y/n, actual_recovery=y_a, positive_loss=m[1,0]/n,
                     reverse_change=m[0,1]/n, net_extra_loss=drop,
                     recovery_among_pre_stable_exposed=(
                         np.mean([boolean(r,"recovered") and boolean(r,"survived") for r in data
                                  if boolean(r,"pre_push_stable") and boolean(r,"actual_exposed")])
                         if any(boolean(r,"pre_push_stable") and boolean(r,"actual_exposed") for r in data) else None)))
            profiles.append(dict(root, n_no_push=len(base),
                                 ordinary_no_push=np.mean([boolean(r,"task_success") for r in base]),
                                 strict_no_push=base_y/len(base), fixed_rmse_no_push=mean_field(base,"fixed_horizon_rmse"),
                                 strong_auc=(rates[3]+2*rates[4.5]+rates[6])/4,
                                 **{f"recovered_survived_a_{a}":v for a,v in rates.items()}))
    for name, data in (("paired_motion_push_outcomes",pairs), ("paired_episodes",matched_rows),
                       ("failure_decomposition",failures), ("speed_tracking_diagnostics",tracking),
                       ("per_seed_capability_profile",profiles), ("source_audit",provenance)):
        write_rows(out / f"{name}.csv", data)
    print(f"Verified {sum(r['rows'] for r in provenance)} rows, {len(matched_rows)} dose/no-dose pairs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v6", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint-root", type=Path)
    a = p.parse_args()
    run(a.v6, a.output, a.checkpoint_root)

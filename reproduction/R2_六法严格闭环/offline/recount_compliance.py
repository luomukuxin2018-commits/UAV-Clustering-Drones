"""Recount Q64 incumbent-head compliance from the published batch archives."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from itertools import product
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
DRONES = HERE.parents[1]
EXPERIMENTS = DRONES / "代码文件" / "实验项目" / "BHCM_v10_实验"
Q64 = EXPERIMENTS / "Q64_新测试批_补充对比"
RAW = Q64 / "server_pull" / "all" / "raw" / "srv_test"
REFERENCE = DRONES / "R1_本地补充实验_20261221" / "weights.csv"
MOTIONS = ("M1", "M2")
SIZES = (100, 200, 400)
TRACE_COUNTS = (30, 30, 27)
WEIGHTS = ("sizes", "traces", "node_time")
FIRST_TICK, LAST_TICK = 1, 300
TICKS = LAST_TICK - FIRST_TICK + 1
EXPECTED_RUNS = 7830
TOLERANCE_PP = 1e-11


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def planned_runs():
    config_path = Q64 / "config.json"
    config = load(config_path)
    manifest_path = Q64 / "traces_manifest_test.json"
    manifest = load(manifest_path)
    manifest_sha = sha(manifest_path)
    require(manifest_sha == (Q64 / "manifest_sha256.txt").read_text().strip(), "Q64 manifest hash")
    arms = tuple(config["arms"])
    require(len(arms) == 15, "Expected 15 methods and starting conditions")
    traces = [r for r in manifest["rows"] if not all(
        r[key] == value for key, value in config["excluded"].items()
    )]
    require(len(manifest["rows"]) == 180 and len(traces) == 174, "Q64 trace coverage")
    counts = Counter((r["mobility"], r["N"]) for r in traces)
    require(counts == {(m, n): k for m in MOTIONS for n, k in zip(SIZES, TRACE_COUNTS)}, counts)
    constraints = [tuple(c) for c in manifest["constraints"]]
    require(len(set(constraints)) == 3, "Expected three distinct constraint groups")
    expected = {
        f"{trace['id']}-L{l}U{u}H{h}/{arm}W_r1": (trace, (l, u, h), arm)
        for trace, (l, u, h), arm in product(traces, constraints, arms)
    }
    plan = load(RAW / "plan.json")
    launch = load(RAW / "launch_summary.json")
    require(plan["phase"] == "test" and plan["tag"] == "srv_test" and
            plan["config_sha256"] == sha(config_path), "Q64 formal plan metadata")
    require(len(plan["tasks"]) == len(expected) == EXPECTED_RUNS and
            {task["id"] for task in plan["tasks"]} == set(expected), "Formal plan coverage")
    for task in plan["tasks"]:
        trace, constraint, arm = expected[task["id"]]
        require((task["unit"], task["run"], task["rep"], task["N"], task["mob"], task["cons"]) ==
                (task["id"].split("/")[0], arm + "W", 1, trace["N"], trace["mobility"], list(constraint)),
                task["id"])
    require(launch["exit_code"] == 0 and launch["runs_done"] == launch["total"] == EXPECTED_RUNS and
            not any(launch[k] for k in ("voids", "missing", "failures", "unjudged", "stopped", "start_gate")),
            "Formal Q64 batch did not finish cleanly")
    require(load(RAW / "hash_check.json")["passed"], "Archived batch hash check")
    return arms, manifest_sha, expected


def count_run(run_id, trace, constraint, arm, manifest_sha, starts, own_start):
    folder = RAW / run_id
    unit = run_id.split("/")[0]
    size, motion = trace["N"], trace["mobility"]
    result = load(folder / "result.json")
    committed = load(folder / "committed.json")
    require((committed["unit"], committed["run"], committed["rep"]) == (unit, arm + "W", 1),
            f"{run_id}: inconsistent commit")
    require((result["unit"], result["run"], result["arm"], result["mode"], result["rep"]) ==
            (unit, arm + "W", arm, "W", 1), f"{run_id}: inconsistent result identity")
    require((result["trace"], result["trace_sha256"], result["manifest_sha256"]) ==
            (trace["id"], trace["sha256"], manifest_sha), f"{run_id}: inconsistent trace")
    require((result["N"], result["mobility"], result["L"], result["U"], result["H"]) ==
            (size, motion, *constraint), f"{run_id}: inconsistent constraints")
    require(not result["excluded"] and not result["void"]["void"] and
            (result["t_first"], result["t_last"]) == (FIRST_TICK, LAST_TICK),
            f"{run_id}: excluded, void or incomplete")
    start_hash = ""
    if not own_start:
        if unit not in starts:
            start_dir = RAW / unit / "start_GL"
            start = load(start_dir / "start.json")
            require((start["unit"], start["trace_sha256"], start["arm"], start["t"]) ==
                    (unit, trace["sha256"], "GL", FIRST_TICK), f"{unit}: shared start metadata")
            require(sha(start_dir / "partition.json") == start["partition_sha256"],
                    f"{unit}: shared start hash")
            starts[unit] = start["partition_sha256"]
        start_hash = starts[unit]
        require(result["start"]["partition_sha256"] == start_hash, f"{run_id}: shared start used")

    archive_path = folder / "archive.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        served = archive["served"]
    require(served.dtype == np.uint8 and served.shape == (LAST_TICK + 1, (size + 7) // 8),
            f"{run_id}: unexpected packed mask shape or type")
    numerator = int(np.unpackbits(served[FIRST_TICK:LAST_TICK + 1],
                                 axis=1, count=size, bitorder="big").sum())
    excluded_frame0_count = int(np.unpackbits(served[0], count=size, bitorder="big").sum())
    denominator = TICKS * size
    require(abs(numerator / denominator - result["summary"]["A_node"]) <= 1e-12,
            f"{run_id}: mask count differs from archived summary")
    return dict(
        run_id=run_id, unit=unit, trace=trace["id"], motion=motion, N=size,
        L=constraint[0], U=constraint[1], H=constraint[2], arm=arm,
        start="own" if own_start else "GL", start_partition_sha256=start_hash,
        trace_sha256=trace["sha256"], t_first=FIRST_TICK, t_last=LAST_TICK,
        numerator=numerator, denominator=denominator, excluded_frame0_count=excluded_frame0_count,
        archive=archive_path.relative_to(DRONES).as_posix(),
    )


def ratios(by_size, weight, model_count):
    denominators = [by_size[n][1] for n in SIZES]
    if weight == "sizes":
        common = math.lcm(*denominators)
        multipliers = [common // denominator for denominator in denominators]
    elif weight == "traces":
        common_size = math.lcm(*SIZES)
        multipliers = [common_size // n for n in SIZES]
    else:
        multipliers = [1] * len(SIZES)
    numerator = sum(by_size[n][0] * k for n, k in zip(SIZES, multipliers))
    denominator = sum(d * k for d, k in zip(denominators, multipliers))
    fields = dict(numerator=numerator, denominator=denominator, value_pct=100 * numerator / denominator)
    for size, expected_count, multiplier in zip(SIZES, TRACE_COUNTS, multipliers):
        physical_num, physical_den = by_size[size]
        require(physical_den == size * TICKS * 3 * expected_count * model_count,
                f"N={size}: unexpected UAV-timestep denominator")
        fields[f"numerator_N{size}"] = physical_num
        fields[f"denominator_N{size}"] = physical_den
        fields[f"count_multiplier_N{size}"] = multiplier
    return fields


def aggregate(runs, arms):
    reference = {}
    with REFERENCE.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = row["motion"], row["weight"], row["arm"]
            require(key not in reference, f"Duplicate R1 reference row: {key}")
            reference[key] = row
    reference_keys = set(product(MOTIONS, WEIGHTS, arms))
    require(set(reference) == reference_keys and len(reference) == 90, "R1 reference coverage")

    numerators, denominators = Counter(), Counter()
    for row in runs:
        key = row["motion"], row["arm"], row["N"]
        numerators[key] += row["numerator"]
        denominators[key] += row["denominator"]
    results = []
    for motion, weight, arm in product((*MOTIONS, "M1+M2"), WEIGHTS, arms):
        models = MOTIONS if motion == "M1+M2" else (motion,)
        by_size = {
            n: (sum(numerators[m, arm, n] for m in models),
                sum(denominators[m, arm, n] for m in models))
            for n in SIZES
        }
        fields = ratios(by_size, weight, len(models))
        trrs_by_size = {
            n: (sum(numerators[m, "TRrs", n] for m in models),
                sum(denominators[m, "TRrs", n] for m in models))
            for n in SIZES
        }
        trrs_fields = ratios(trrs_by_size, weight, len(models))
        delta_pp = 100 * (trrs_fields["numerator"] - fields["numerator"]) / fields["denominator"]
        if weight == "node_time":
            require(fields["denominator"] == 17820000 * len(models), f"{motion}: pooled denominator")
        key = motion, weight, arm
        ref = reference.get(key)
        prior = float(ref["value"]) if ref else None
        prior_delta = float(ref["TRrs_minus_arm"]) if ref else None
        error = fields["value_pct"] - prior if ref else None
        delta_error = delta_pp - prior_delta if ref else None
        if ref:
            require(abs(error) <= TOLERANCE_PP and abs(delta_error) <= TOLERANCE_PP,
                    f"{key}: differs from R1 by {error} pp, TRrs delta differs by {delta_error} pp")
        results.append(dict(motion=motion, weight=weight, arm=arm, **fields,
                            TRrs_minus_arm_pp=delta_pp, R1_value_pct=prior, difference_pp=error,
                            R1_TRrs_minus_arm_pp=prior_delta, difference_of_delta_pp=delta_error))
    return results


def write_csv(filename, records):
    with (HERE / filename).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--sample", action="store_true", help="Validate the plan and 30 archives without writing.")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    arms, manifest_sha, expected = planned_runs()
    starts = {}
    selected = sorted(expected)
    if args.sample:
        selected = [key for key in selected if key.startswith((
            "test-q64-m1-n100-corridor-d12-i000-L10U20H4/",
            "test-q64-m2-n400-gauss_clusters-d12-i000-L8U12H3/",
        ))]
        require(len(selected) == 30, "Expected two sample units and all 15 arms")
    own_starts = {"O1", "O2", "O3", "V"}
    runs = []
    for index, key in enumerate(selected, start=1):
        trace, constraint, arm = expected[key]
        runs.append(count_run(key, trace, constraint, arm, manifest_sha, starts, arm in own_starts))
        if index % 1000 == 0:
            print(f"Read {index}/{len(selected)} archives.", flush=True)
    if args.sample:
        print(f"Validated {len(runs)} archive masks and the {len(expected)} task plan.")
        return
    summary = aggregate(runs, arms)
    write_csv("compliance_runs.csv", runs)
    write_csv("compliance_weights.csv", summary)
    verified = [r for r in summary if r["R1_value_pct"] is not None]
    print(f"Read {len(runs)} archives on CPU {args.cpu} and reproduced {len(verified)} R1 values.")
    print(f"Maximum R1 difference: {max(abs(r['difference_pp']) for r in verified):.3g} pp.")


if __name__ == "__main__":
    main()

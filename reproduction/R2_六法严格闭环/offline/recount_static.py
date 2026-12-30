"""Recount static matched-instance comparisons from Q51, Q53 and Q54."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import psutil
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DRONES = HERE.parents[1]
EXPERIMENTS = DRONES / "代码文件" / "实验项目" / "BHCM_v10_实验"
Q54 = EXPERIMENTS / "Q54_统一测试集补跑"
REF_SUMMARY = Q54 / "summary" / "static.json"
STUDIES = (
    ("A", "Q51_静态分簇最优差距与簇数敏感性", "manifest_q51.json", 600),
    ("B", "Q53_400与500架精确模型度量", "manifest_q53.json", 525),
)
SIZES = (100, 200, 400, 500)
ALGORITHM = "B3E+"
OPPONENTS = ("J2", "G", "J2q21")
PARAMETERS = {
    "J2": dict(burst_length=11, spanning_tree="random", node_repeats=1),
    "G": dict(num_trees=2, max_attempts=250),
    "J2q21": dict(burst_length=2, spanning_tree="random", node_repeats=2),
}
ARMS = (ALGORITHM, *OPPONENTS)
FIELDS = ("id", "graph", "N", "L", "U", "H", "Kstar", "family", "block", "target_degree")
BUDGET = 30.0
TAU = 7.0
BOOT_REPLICATES = 10000
BOOT_SEED = 20261028
ARCHIVE_TIME_RESOLUTION = 0.0001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed_records(path, kind=None):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line, payload in enumerate(handle, start=1):
            row = json.loads(payload)
            if kind is not None and row.get("kind") != kind:
                continue
            require(row["id"] not in records, f"{path}:{line}: duplicate {row['id']}")
            records[row["id"]] = (line, row)
    return records


def source_label(path, line):
    return f"{path.relative_to(DRONES).as_posix()}:{line}"


def matched_instances(sample):
    for group, name, manifest_name, expected_n in STUDIES:
        batch = EXPERIMENTS / name
        manifest = load(Q54 / "static" / manifest_name)["rows"]
        kept = {row["id"]: row for row in manifest if not row["ruled_out"]}
        require(len(kept) == expected_n, f"{manifest_name}: unexpected retained count")
        original_source = batch / "server_pull" / "all" / "raw" / "formal" / "results.jsonl"
        q54_source = Q54 / "server_pull" / "all" / "static" / "raw" / group / "results.jsonl"
        originals = indexed_records(original_source, kind="H")
        q54_records = indexed_records(q54_source)
        require(set(originals) == set(q54_records) == set(kept),
                f"{group}: source IDs differ from manifest: original missing "
                f"{sorted(set(kept) - set(originals))[:10]}, Q54 missing {sorted(set(kept) - set(q54_records))[:10]}")
        selected = sorted(kept)
        if sample:
            selected = selected[:2] + selected[-2:]
        for instance_id in selected:
            row = kept[instance_id]
            old_line, old = originals[instance_id]
            new_line, new = q54_records[instance_id]
            require(old["group"] == "formal" and new["group"] == group, f"{instance_id}: wrong source phase")
            require(all(old[k] == new[k] == row[k] for k in FIELDS), f"{instance_id}: incompatible instance keys")
            require(old["instance_sha256"] == new["instance_sha256"] == row["sha256"],
                    f"{instance_id}: incompatible instance hash")
            graph_path = batch / "server_pull" / "all" / "inputs" / "test" / Path(row["path"]).name
            require(sha(graph_path) == row["sha256"], f"{instance_id}: graph hash")
            with np.load(graph_path, allow_pickle=False) as graph:
                adj = graph["adjacency"].astype(bool)
            require(adj.shape == (row["N"], row["N"]) and np.array_equal(adj, adj.T),
                    f"{instance_id}: expected symmetric original graph")
            arms = {}
            for arm in ARMS:
                # The official Q54 reader overwrites only the arms actually rerun in Q54.
                in_q54 = arm in new["arm_order"]
                selected_record = new if in_q54 else old
                arms[arm] = (
                    selected_record[arm],
                    source_label(q54_source if in_q54 else original_source, new_line if in_q54 else old_line),
                )
            yield row, adj, arms


def archived_reading(arm_record, arm, budget, row):
    readings = [r for r in arm_record["readings"] if r["t_read"] == budget]
    require(len(readings) == 1, f"{row['id']}/{arm}: missing or duplicate {budget} s readout")
    reading = readings[0] if arm == ALGORITHM else readings[0]["native"]
    full = bool(reading["legal"])
    k = reading.get("K")
    target = full and k == row["Kstar"]
    require(target == bool(reading.get("Kstar_hit")), f"{row['id']}/{arm}: inconsistent target K")
    j, hbar = reading.get("J"), reading.get("hbar")
    if full:
        require(isinstance(j, int) and j >= row["N"] - k and
                math.isclose(hbar, j / (row["N"] - k), abs_tol=1e-12, rel_tol=0),
                f"{row['id']}/{arm}: incompatible hop objective")
    return dict(legal=full, k=k, target=target, j=j, hbar=hbar, available_s=reading.get("t"))


def check_saved_partition(row, adjacency, arm, preserved, reading):
    instance_id = row["id"]
    require(bool(preserved["legal"]) == reading["legal"], f"{instance_id}/{arm}: saved status differs")
    if not reading["legal"]:
        return
    covered = set()
    j_total = 0
    for head, members in preserved["clusters"]:
        member_set = set(members)
        require(len(member_set) == len(members) and row["L"] <= len(members) <= row["U"] and
                head in member_set and not covered.intersection(member_set) and
                all(0 <= member < row["N"] for member in members),
                f"{instance_id}/{arm}: saved clusters violate size, coverage or head membership")
        covered.update(member_set)
        cluster_adj = adjacency[np.ix_(members, members)]
        visited = np.zeros(len(members), dtype=bool)
        frontier = np.array([members.index(head)])
        visited[frontier] = True
        for hops in range(1, row["H"] + 1):
            next_nodes = cluster_adj[frontier].any(axis=0) & ~visited
            if not next_nodes.any():
                break
            j_total += hops * int(next_nodes.sum())
            visited |= next_nodes
            frontier = np.flatnonzero(next_nodes)
        require(visited.all(), f"{instance_id}/{arm}: saved cluster violates hop bound")
    require(len(covered) == row["N"] and len(preserved["clusters"]) == preserved["K"] == reading["k"] and
            j_total == preserved["J"] == reading["j"], f"{instance_id}/{arm}: saved partition objective or coverage")


def algo_timeline(record, row):
    timeline = record["timeline"]
    for previous, following in zip(timeline, timeline[1:]):
        require(previous["t"] <= following["t"] and previous["J"] >= following["J"],
                f"{row['id']}: algorithm 1 incumbent timeline is not monotonic")
    require(all(event["J"] >= row["N"] - row["Kstar"] for event in timeline),
            f"{row['id']}: algorithm 1 incumbent below objective floor")
    return timeline


def incumbent_at(timeline, cutoff):
    return next((event for event in reversed(timeline) if event["t"] <= cutoff), None)


def replay_stop(timeline, floor, lifetime=TAU):
    """Return the incumbent and Q54 replay stop time, given a legal 30 s result."""
    for index, event in enumerate(timeline):
        if event["t"] > BUDGET:
            return timeline[index - 1], BUDGET, "cap"
        if event["J"] == floor:
            return event, event["t"], "bound"
        next_time = timeline[index + 1]["t"] if index + 1 < len(timeline) else math.inf
        stall_time = event["t"] + lifetime
        if stall_time < next_time:
            return (event, BUDGET, "cap") if stall_time > BUDGET else (event, stall_time, "stall")
    return timeline[-1], BUDGET, "cap"


def from_event(event, row):
    if event is None:
        return dict(legal=False, k=None, target=False, j=None, hbar=None, available_s=None)
    k, j = event.get("K", row["Kstar"]), event["J"]
    return dict(legal=True, k=k, target=k == row["Kstar"], j=j,
                hbar=j / (row["N"] - k), available_s=event["t"])


def arm_rows(row, adjacency, arms):
    snapshots = {}
    for arm, (record, source) in arms.items():
        cpu_s = record["cpu_s"]
        require(math.isfinite(cpu_s) and cpu_s >= 0, f"{row['id']}/{arm}: missing measured CPU time")
        if arm != ALGORITHM:
            require(record["budget"] == BUDGET and record["params"] == PARAMETERS[arm],
                    f"{row['id']}/{arm}: unexpected budget or parameters")
        snapshots[arm] = {s: archived_reading(record, arm, s, row) for s in (1.0, BUDGET)}
        check_saved_partition(row, adjacency, arm, record["saved30"], snapshots[arm][BUDGET])

    algorithm_record = arms[ALGORITHM][0]
    timeline = algo_timeline(algorithm_record, row)
    for cutoff, snapshot in snapshots[ALGORITHM].items():
        if snapshot["target"]:
            matching = [event for event in timeline if event["J"] == snapshot["j"]
                        and event["t"] <= cutoff + ARCHIVE_TIME_RESOLUTION]
            require(bool(matching), f"{row['id']}: archived {cutoff} s algorithm 1 incumbent missing from timeline")
            snapshot["available_s"] = min(event["t"] for event in matching)
    stop_s = stop_without_rule_s = None
    reason = "no_target_legal_at_30s"
    stalled = from_event(None, row)
    if snapshots[ALGORITHM][BUDGET]["target"]:
        floor = row["N"] - row["Kstar"]
        incumbent, stop_s, reason = replay_stop(timeline, floor)
        stalled = from_event(incumbent, row)
        require(stalled["target"] and stalled["available_s"] <= stop_s,
                f"{row['id']}: invalid replay incumbent")
        _, stop_without_rule_s, _ = replay_stop(timeline, floor, lifetime=math.inf)

    for arm in OPPONENTS:
        for budget in (1.0, BUDGET):
            yield make_pair(row, arms, arm, f"{budget:g}s", budget, budget,
                            snapshots[ALGORITHM][budget], snapshots[arm][budget])
        yield make_pair(row, arms, arm, "tau7_vs_30s", stop_s, BUDGET, stalled,
                        snapshots[arm][BUDGET], reason, stop_without_rule_s)

        # An archive-rounding guard treats an event at or within one reported
        # time unit of the variable cutoff as unknown. Use the exact 30 s readout
        # wherever the replay is capped at the original deadline.
        diagnostic = None
        diagnostic_status = "no_alg1_replay_cutoff"
        if stop_s == BUDGET:
            diagnostic = snapshots[arm][BUDGET]
            diagnostic_status = "archived_30s_readout"
        elif stop_s is not None:
            events = arms[arm][0]["timeline"]["legal"]
            diagnostic_status = "incumbent_within_time_resolution"
            if not any(abs(event["t"] - stop_s) <= ARCHIVE_TIME_RESOLUTION + 1e-12
                       for event in events):
                diagnostic = from_event(incumbent_at(events, stop_s), row)
                diagnostic_status = "archived_timeline"
        yield make_pair(row, arms, arm, "tau7_same_cutoff_diagnostic", stop_s, stop_s,
                        stalled, diagnostic, reason, stop_without_rule_s, diagnostic_status)


def make_pair(row, arms, arm, budget, algorithm_cutoff, opp_cutoff, a, b,
              stop_reason="", stop_without_rule_s=None, diagnostic_status=""):
    paired = b is not None and a["target"] and b["target"]
    delta_hbar = delta_j = equivalent_delta_j = None
    outcome = ""
    if paired:
        delta_hbar = b["hbar"] - a["hbar"]
        delta_j = b["j"] - a["j"]
        equivalent_delta_j = (row["N"] - row["Kstar"]) * delta_hbar
        require(math.isclose(delta_j, equivalent_delta_j, abs_tol=1e-10, rel_tol=0),
                f"{row['id']}/{arm}: J and hop difference disagree")
        outcome = "win" if delta_j > 0 else "loss" if delta_j < 0 else "tie"
    elif b is None:
        b = {key: None for key in a}
    cpu_a, cpu_b = arms[ALGORITHM][0]["cpu_s"], arms[arm][0]["cpu_s"]
    return dict(
        **{k: row[k] for k in FIELDS}, instance_sha256=row["sha256"], non_heads=row["N"] - row["Kstar"],
        opponent=arm, budget=budget, alg1_source=arms[ALGORITHM][1], opponent_source=arms[arm][1],
        alg1_cutoff_s=algorithm_cutoff, opponent_cutoff_s=opp_cutoff, alg1_stop_reason=stop_reason,
        diagnostic_status=diagnostic_status,
        alg1_stop_without_rule_replay_s=stop_without_rule_s,
        alg1_30s_run_cpu_s=cpu_a, opponent_30s_run_cpu_s=cpu_b,
        alg1_cpu_by_cutoff_s=min(cpu_a, algorithm_cutoff) if algorithm_cutoff is not None else None,
        opponent_cpu_by_cutoff_s=min(cpu_b, opp_cutoff) if opp_cutoff is not None else None,
        **{f"alg1_{key}": value for key, value in a.items()},
        **{f"opponent_{key}": value for key, value in b.items()},
        common_target_legal=paired, delta_hbar=delta_hbar, delta_j=delta_j,
        delta_j_from_hbar=equivalent_delta_j, alg1_result=outcome,
    )


def graph_bca(records, metric):
    """Resample complete graphs, keeping all included constraint rows together."""
    groups = defaultdict(list)
    for record in records:
        groups[record["graph"]].append(record[metric])
    blocks = [groups[key] for key in sorted(groups)]
    n_graphs = len(blocks)
    if n_graphs < 2:
        return None, None, n_graphs
    sums = np.array([sum(block) for block in blocks], dtype=float)
    sizes = np.array([len(block) for block in blocks], dtype=float)
    point = sums.sum() / sizes.sum()
    rng = np.random.default_rng(BOOT_SEED)
    estimates = []
    for _ in range(BOOT_REPLICATES // 1000):
        draw = rng.integers(0, n_graphs, (1000, n_graphs))
        estimates.extend(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    estimates = np.array(estimates)
    if np.ptp(estimates) < 1e-14:
        return point, point, n_graphs
    jackknife = (sums.sum() - sums) / (sizes.sum() - sizes)
    residuals = jackknife.mean() - jackknife
    denominator = 6 * (residuals @ residuals) ** 1.5
    acceleration = (residuals ** 3).sum() / denominator if denominator else 0
    share = (np.count_nonzero(estimates < point) + 0.5 * np.count_nonzero(estimates == point)) / BOOT_REPLICATES
    bias = norm.ppf(np.clip(share, 0.5 / BOOT_REPLICATES, 1 - 0.5 / BOOT_REPLICATES))
    z = norm.ppf([0.025, 0.975]) + bias
    lo, hi = np.quantile(estimates, norm.cdf(bias + z / (1 - acceleration * z)))
    return float(lo), float(hi), n_graphs


def expected_reference(n, arm, budget, reference):
    if budget == "1s" and arm == "G":
        test, group = f"N{n} B3E+-G hbar 1s", "S4"
    elif budget == "30s" and arm == "J2q21":
        test, group = f"N{n} J2q21 hbar 30s", "S4"
    elif budget == "30s" and n == 500:
        test, group = ("N500 B3E+-G hbar 30s" if arm == "G" else "N500 J2 hbar 30s"), "S4"
    elif budget == "30s":
        test, group = f"N{n} {arm} hbar", "S2" if arm == "G" else "S1"
    elif budget == "tau7_vs_30s" and arm == "G":
        test, group = f"N{n} G tau7", "S4"
    elif budget == "tau7_vs_30s" and arm == "J2" and n < 500:
        test, group = f"N{n} J2 hbar", "S3"
    else:
        return None
    matches = [r for r in reference["statements"] if r["test"] == test and r["group"] == group]
    require(len(matches) == 1, f"Reference test not found: {group}/{test}")
    return matches[0]


def mean_of(records, column):
    numbers = [r[column] for r in records if r[column] is not None]
    return fmean(numbers) if numbers else None


def summarize(records, reference):
    groups = defaultdict(list)
    for row in records:
        groups[row["N"], row["opponent"], row["budget"]].append(row)
    summaries = []
    for (n, arm, budget), subset in sorted(groups.items()):
        available = [r for r in subset if r["opponent_legal"] is not None]
        paired = [r for r in subset if r["common_target_legal"]]
        counts = Counter(r["alg1_result"] for r in paired)
        legal_a = sum(r["alg1_target"] for r in available)
        legal_b = sum(r["opponent_target"] for r in available)
        full_legal_a = sum(r["alg1_legal"] for r in available)
        full_legal_b = sum(r["opponent_legal"] for r in available)
        only_a = sum(r["alg1_target"] and not r["opponent_target"] for r in available)
        only_b = sum(r["opponent_target"] and not r["alg1_target"] for r in available)
        hbar_mean = mean_of(paired, "delta_hbar")
        hbar_baseline = mean_of(paired, "opponent_hbar")
        if budget == "30s":
            counts_30s = reference["counts"][str(n)]
            require(counts_30s["instances"] == len(subset) and counts_30s[ALGORITHM] == legal_a,
                    f"N{n}: 30 s algorithm 1 legal count differs from Q54")
            if arm != "J2q21":
                require(counts_30s[arm] == legal_b, f"N{n}/{arm}: 30 s opponent legal count differs from Q54")
        if budget == "tau7_vs_30s":
            stop_ref = reference["stop_times"][str(n)]
            replayed = [r for r in subset if r["alg1_target"]]
            reasons = Counter(r["alg1_stop_reason"] for r in replayed)
            require(len(replayed) == stop_ref["n"] and
                    abs(mean_of(replayed, "alg1_cutoff_s") - stop_ref["mean"]) <= 1e-12 and
                    abs(mean_of(replayed, "alg1_stop_without_rule_replay_s") - stop_ref["mean_without_rule"]) <= 1e-12 and
                    all(reasons[k] == v for k, v in stop_ref["reasons"].items()),
                    f"N{n}: stop times differ from Q54")
        ref = expected_reference(n, arm, budget, reference)
        if ref:
            require(len(paired) == ref["n"] and abs(hbar_mean + ref["estimate"]) <= 1e-12,
                    f"N{n}/{arm}/{budget}: archived Q54 point estimate or paired n differs")
        h_lo, h_hi, graph_count = graph_bca(paired, "delta_hbar")
        j_lo, j_hi, _ = graph_bca(paired, "delta_j")
        for item in available:
            item["delta_target_legal"] = float(item["alg1_target"]) - float(item["opponent_target"])
        legal_lo, legal_hi, legal_graph_count = graph_bca(available, "delta_target_legal")
        for item in available:
            del item["delta_target_legal"]
        summaries.append(dict(
            N=n, opponent=arm, budget=budget, retained_instances=len(subset),
            available_instances=len(available), missing_diagnostic_instances=len(subset) - len(available),
            legal_denom=len(available), legal_graphs=legal_graph_count,
            alg1_full_legal=full_legal_a, opponent_full_legal=full_legal_b,
            alg1_full_legal_rate=full_legal_a / len(available) if available else None,
            opponent_full_legal_rate=full_legal_b / len(available) if available else None,
            alg1_target_legal=legal_a, opponent_target_legal=legal_b,
            alg1_target_legal_rate=legal_a / len(available) if available else None,
            opponent_target_legal_rate=legal_b / len(available) if available else None,
            target_legal_rate_diff=(legal_a - legal_b) / len(available) if available else None,
            target_legal_rate_diff_lo=legal_lo, target_legal_rate_diff_hi=legal_hi,
            only_alg1_target_legal=only_a, only_opp_target_legal=only_b,
            neither_target_legal=len(available) - only_a - only_b - len(paired),
            common_target_legal=len(paired), common_target_legal_graphs=graph_count,
            alg1_win=counts["win"], tie=counts["tie"], alg1_loss=counts["loss"],
            alg1_mean_hbar=mean_of(paired, "alg1_hbar"), opponent_mean_hbar=hbar_baseline,
            mean_delta_hbar=hbar_mean, mean_delta_hbar_lo=h_lo, mean_delta_hbar_hi=h_hi,
            mean_relative_hbar_saving_pct=100 * hbar_mean / hbar_baseline if paired else None,
            sum_delta_j=sum(r["delta_j"] for r in paired), mean_delta_j=mean_of(paired, "delta_j"),
            mean_delta_j_lo=j_lo, mean_delta_j_hi=j_hi,
            alg1_mean_30s_run_cpu_s=mean_of(available, "alg1_30s_run_cpu_s"),
            opponent_mean_30s_run_cpu_s=mean_of(available, "opponent_30s_run_cpu_s"),
            alg1_mean_cpu_by_cutoff_s=mean_of(available, "alg1_cpu_by_cutoff_s"),
            opponent_mean_cpu_by_cutoff_s=mean_of(available, "opponent_cpu_by_cutoff_s"),
            alg1_mean_cpu_by_cutoff_paired_s=mean_of(paired, "alg1_cpu_by_cutoff_s"),
            opponent_mean_cpu_by_cutoff_paired_s=mean_of(paired, "opponent_cpu_by_cutoff_s"),
            alg1_mean_incumbent_available_paired_s=mean_of(paired, "alg1_available_s"),
            opponent_mean_incumbent_available_paired_s=mean_of(paired, "opponent_available_s"),
            Q54_test=ref["test"] if ref else None, Q54_group=ref["group"] if ref else None,
            Q54_mean_delta_hbar=-ref["estimate"] if ref else None,
            Q54_delta_hbar_lo=-ref["hi"] if ref else None, Q54_delta_hbar_hi=-ref["lo"] if ref else None,
            Q54_alpha=ref.get("level", 0.05) if ref else None,
        ))
    return summaries


def write_csv(filename, records):
    with (HERE / filename).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--sample", action="store_true", help="Validate eight instances without writing.")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    records = []
    for row, adj, arms in matched_instances(args.sample):
        records.extend(arm_rows(row, adj, arms))
    n_instances = len({r["id"] for r in records})
    if args.sample:
        require(n_instances == 8, "Expected eight test instances")
        print(f"Validated {n_instances} static instances and {len(records)} pair records.")
        return
    require(n_instances == 1125 and len(records) == 1125 * len(OPPONENTS) * 4, "Static pair coverage")
    summaries = summarize(records, load(REF_SUMMARY))
    require(len(summaries) == len(SIZES) * len(OPPONENTS) * 4, "Static summary coverage")
    write_csv("static_pairs.csv", records)
    write_csv("static_summary.csv", summaries)
    print(f"Recomputed {n_instances} static instances, {len(records)} pair records and {len(summaries)} summaries on CPU {args.cpu}.")


if __name__ == "__main__":
    main()

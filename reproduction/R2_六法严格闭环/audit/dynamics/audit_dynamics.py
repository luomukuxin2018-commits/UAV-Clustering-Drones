from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import traceback

for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
R2 = HERE.parents[1]
Q64 = next(R2.parent.glob("*/*/BHCM*/Q64*/server_pull/all"))
FORMAL = R2 / "formal"
METHODS = ("Vs", "O1s", "O2s", "O3s", "TRrs", "LRc")
STEPS = 300
CONSTRAINTS = {(5, 10, 2), (8, 12, 3), (10, 20, 4)}
COUNT_FIELDS = (
    "served_uav_ticks", "evaluated_uav_ticks", "transitions", "migration",
    "moved", "joined", "left", "head_changes", "unassigned_uav_ticks",
    "incumbent_illegal_clusters", "incumbent_illegal_uav_ticks", "illegal_installations",
)
CALL_OUTCOMES = ("installed", "partial", "rejected", "noop", "failed", "cancelled", "censored")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def normalized(raw):
    return tuple(sorted((tuple(sorted(members)), head) for members, head in raw))


def bits(values):
    return sum(1 << x for x in values)


def migration(old, new, old_mask, new_mask, membership_mask):
    joined = (new_mask & ~old_mask).bit_count()
    left = (old_mask & ~new_mask).bit_count()
    if old.keys() == new.keys():
        return 0, 0, 0, 0, sum(old[k] != new[k] for k in old)
    old_keys = tuple(old)
    new_keys = tuple(new)
    a = [membership_mask[k] for k in old_keys]
    b = [membership_mask[k] for k in new_keys]
    overlap = np.array([(x & y).bit_count() for x in a for y in b], dtype=np.int16).reshape(len(a), len(b))
    row, col = linear_sum_assignment(overlap, maximize=True)
    kept = int(overlap[row, col].sum())
    changed = (old_mask | new_mask).bit_count() - kept
    moved = (old_mask & new_mask).bit_count() - kept
    reheaded = sum(overlap[i, j] > 0 and old[old_keys[i]] != new[new_keys[j]] for i, j in zip(row, col))
    return changed, moved, joined, left, reheaded


class Check:
    def __init__(self, trace):
        self.trace = trace
        self.unit = None
        self.arm = None
        self.diffs = []
        self.counts = Counter()

    def compare(self, name, observed, expected, **where):
        self.counts[name] += 1
        if observed != expected:
            self.diffs.append(dict(category=name, trace=self.trace, unit=self.unit, arm=self.arm,
                                   observed=observed, expected=expected, **where))

    def validate(self, name, condition, **where):
        self.compare(name, bool(condition), True, **where)


class Graph:
    def __init__(self, check, manifest):
        location = Q64 / "traces" / "test" / (check.trace + ".npz")
        sha = digest(location.read_bytes())
        check.compare("trace_source_file_hash", sha, manifest["sha256"])
        with np.load(location, allow_pickle=False) as data:
            self.n = data["positions"].shape[1]
            coords = data["positions"]
            radius = float(data["radius"])
            drop = data["bad_bits"]
            meta = json.loads(data["metadata"].item())
        self.full_mask = (1 << self.n) - 1
        self.membership_mask = {}
        self.legal_cache = {}
        self.neighbors = []
        self.hashes = []
        check.compare("trace_node_count", self.n, manifest["N"])
        check.compare("trace_coordinate_shape", list(coords.shape), [STEPS + 1, self.n, 2])
        check.compare("trace_radius", radius, manifest["radius"])
        i, j = np.triu_indices(self.n, k=1)
        check.compare("trace_bad_bits_shape", list(drop.shape), [STEPS + 1, (len(i) + 7) // 8])
        with np.load(FORMAL / "graphs" / (check.trace + ".npz"), allow_pickle=False) as archived:
            archived_matrix = archived["adjacency"]
            archived_hashes = archived["graph_sha256"]
            check.compare("graph_archive_trace_hash", archived["trace_sha256"].item(), sha)
            check.compare("graph_archive_nodes", archived["n"].item(), self.n)
            check.compare("graph_archive_bitorder", archived["bitorder"].item(), "big")
            check.compare("graph_archive_shape", list(archived_matrix.shape),
                          [STEPS + 1, (self.n * self.n + 7) // 8])
            check.compare("graph_archive_hashes_count", len(archived_hashes), STEPS + 1)
        matrix = np.zeros((self.n, self.n), dtype=bool)
        for tick in range(STEPS + 1):
            displacement_x, displacement_y = (coords[tick, i] - coords[tick, j]).T
            available = displacement_x**2 + displacement_y**2 <= radius**2
            available &= ~np.unpackbits(drop[tick], count=len(i), bitorder="big").astype(bool)
            matrix[i, j] = available
            matrix[j, i] = available
            packed = np.packbits(matrix, bitorder="big")
            if not np.array_equal(packed, archived_matrix[tick]):
                mismatched = np.flatnonzero(packed ^ archived_matrix[tick])
                differing = np.unpackbits(packed ^ archived_matrix[tick], count=self.n*self.n)
                check.validate("graph_matrix", False, tick=tick, differing_entries=int(differing.sum()),
                               first_differing_entry=np.argwhere(differing.reshape(self.n, self.n))[:5].tolist(),
                               first_differing_packed_offsets=mismatched[:5].tolist())
            else:
                check.counts["graph_matrix"] += 1
            graph_sha = digest(packed.tobytes())
            self.hashes.append(graph_sha)
            check.compare("graph_digest", graph_sha, archived_hashes[tick].item(), tick=tick)
            small_endian = np.packbits(matrix, axis=1, bitorder="little")
            self.neighbors.append(tuple(int.from_bytes(row, byteorder="little") for row in small_endian))
        self.file_hash = sha

    def connected(self, tick, cluster, constraint):
        members, head = cluster
        low, high, hops = constraint
        if not low <= len(members) <= high or head not in members:
            return False
        key = members, head, hops
        try:
            history = self.legal_cache[key]
        except KeyError:
            history = bytearray(STEPS + 1)
            self.legal_cache[key] = history
        known = history[tick]
        if known:
            return known == 2
        member_mask = self.membership_mask[members]
        neighbors = self.neighbors[tick]
        seen = frontier = 1 << head
        for _ in range(hops):
            new = 0
            todo = frontier
            while todo:
                node = todo & -todo
                new |= neighbors[node.bit_length() - 1]
                todo ^= node
            frontier = new & member_mask & ~seen
            seen |= frontier
            if seen == member_mask or not frontier:
                break
        answer = seen == member_mask
        history[tick] = 2 if answer else 1
        return answer

    def partition(self, raw, check, tick, label):
        members_map = {}
        union = 0
        for members, head in raw:
            key = tuple(members)
            if key not in self.membership_mask:
                key = tuple(sorted(key))
                if not key or key[0] < 0 or key[-1] >= self.n or len(key) != len(set(key)):
                    check.validate("partition_members", False, tick=tick, label=label, members=list(key), head=head)
                    raise ValueError("Invalid partition member data")
                self.membership_mask[key] = bits(key)
            mask = self.membership_mask[key]
            if union & mask:
                check.validate("partition_disjoint", False, tick=tick, label=label, members=list(key), head=head)
                raise ValueError("Overlapping partition")
            if head not in key:
                check.validate("partition_head_in_members", False, tick=tick, label=label, members=list(key), head=head)
            union |= mask
            members_map[key] = head
        return members_map, union

    def score(self, tick, frame, constraint):
        legal = illegal_count = illegal_nodes = 0
        for cluster in frame.items():
            size = len(cluster[0])
            if self.connected(tick, cluster, constraint):
                legal += size
            else:
                illegal_count += 1
                illegal_nodes += size
        return legal, illegal_count, illegal_nodes


def missing_ids(mask, n):
    return [x for x in range(n) if (mask >> x) & 1]


def audit_event_graphs(raw, graph, check):
    def event_hash(field, tick, logged, **where):
        check.validate("graph_event_tick_bounds", 0 <= tick <= STEPS, tick=tick, field=field, **where)
        if 0 <= tick <= STEPS:
            check.compare("graph_event_" + field, graph.hashes[tick], logged, tick=tick, **where)

    for category in ("launches", "installs", "head_refresh"):
        for row in raw[category]:
            if "graph_sha256" in row:
                event_hash(category, row["t"], row["graph_sha256"], task=row.get("task"))
    for call in raw["calls"]:
        for field, when in (("launch_graph_sha256", "t_launch"), ("release_graph_sha256", "resolved_at")):
            if call.get(field) is not None:
                event_hash(field, call[when], call[field], task=call.get("id"))


def audit_install_events(raw, graph, constraint, check):
    invalid = set()
    for row in raw["installs"]:
        tick = row["t"]
        old, old_mask = graph.partition(row["old"], check, tick, "install_old")
        output, _ = graph.partition(row["output"], check, tick, "install_output")
        if check.arm != "TRrs":
            _, candidate_mask = graph.partition(row["candidate"], check, tick, "install_candidate")
            check.compare("event_old_unassigned", missing_ids(graph.full_mask ^ old_mask, graph.n),
                          sorted(row["old_unassigned"]), tick=tick, task=row["task"])
            check.compare("event_candidate_unassigned", missing_ids(graph.full_mask ^ candidate_mask, graph.n),
                          sorted(row["candidate_unassigned"]), tick=tick, task=row["task"])
        for members, head in output.items():
            if old.get(members) == head:
                continue
            check.counts["event_install_changed_headed_cluster"] += 1
            legal = graph.connected(tick, (members, head), constraint)
            if members not in old:
                check.counts["event_install_new_membership"] += 1
            if not legal:
                invalid.add((tick, members, head))
                check.validate("illegal_install_output", False, tick=tick, task=row["task"],
                               members=list(members), head=head)
        for decision in row["decisions"]:
            for cluster_field, score_field in (("old", "score_old"), ("candidate", "score_new")):
                frame, _ = graph.partition(decision[cluster_field], check, tick, "decision_" + cluster_field)
                check.compare("component_" + score_field, graph.score(tick, frame, constraint)[0],
                              decision[score_field], tick=tick, task=row["task"], leader=decision["leader"])
    return invalid


def audit_method(entry, start, graph, arm, committed, check):
    check.arm = arm
    unit = entry["unit"]
    constraint = tuple(entry["constraint"])
    source = FORMAL / "raw" / unit / (arm + ".json.gz")
    packed = source.read_bytes()
    file_hash = digest(packed)
    check.compare("run_compressed_hash", file_hash, committed["sha256"])
    check.compare("run_compressed_size", len(packed), committed["bytes"])
    log = json.loads(gzip.decompress(packed))
    check.compare("run_case", log["case"], entry)
    check.compare("run_method", log["arm"], arm)
    check.compare("run_position", log["position"], entry["order"].index(arm))
    check.compare("run_limit", log["limit"], STEPS)
    check.compare("run_n_frames", len(log["frames"]), STEPS)
    check.compare("run_n_served_values", len(log["served"]), STEPS)
    check.compare("run_graph_archive", log["graph"].replace("\\", "/"),
                  "graphs/" + entry["trace"] + ".npz")
    check.compare("initial_log_equals_start", normalized(log["initial"]), start)
    check.compare("first_frame_equals_start", normalized(log["frames"][0]), start)
    audit_event_graphs(log, graph, check)
    invalid = audit_install_events(log, graph, constraint, check)
    old = None
    old_mask = 0
    last_raw_frame = None
    metrics = np.zeros((STEPS, 10), dtype=np.int16)
    for tick, raw_frame in enumerate(log["frames"], start=1):
        if raw_frame == last_raw_frame:
            frame, mask = old, old_mask
        else:
            frame, mask = graph.partition(raw_frame, check, tick, "deployed")
        served, illegal_clusters, illegal_nodes = graph.score(tick, frame, constraint)
        unassigned = graph.n - mask.bit_count()
        check.compare("frame_served", served, log["served"][tick - 1], tick=tick)
        check.compare("frame_node_accounting", served+illegal_nodes+unassigned, graph.n, tick=tick)
        check.counts["deployed_cluster_frames"] += len(frame)
        metrics[tick-1, :4] = served, unassigned, illegal_clusters, illegal_nodes
        if old is not None:
            metrics[tick-1, 4:9] = migration(old, frame, old_mask, mask, graph.membership_mask)
            if frame != old:
                for members, head in frame.items():
                    if old.get(members) == head:
                        continue
                    check.counts["frame_changed_headed_cluster"] += 1
                    if members not in old:
                        metrics[tick-1, 9] += 1
                        check.counts["frame_new_membership"] += 1
                    else:
                        check.counts["frame_pure_rehead"] += 1
                    legal = graph.connected(tick, (members, head), constraint)
                    if not legal:
                        invalid.add((tick, members, head))
                        check.validate("illegal_new_deployed_cluster", False, tick=tick, head=head,
                                       members=list(members), changed_membership=members not in old)
            check.counts["frame_migration"] += 1
        old, old_mask = frame, mask
        last_raw_frame = raw_frame

    sums = metrics.sum(axis=0).tolist()
    counts = dict(served_uav_ticks=sums[0], evaluated_uav_ticks=graph.n * STEPS, transitions=STEPS-1,
                  migration=sums[4], moved=sums[5], joined=sums[6], left=sums[7], head_changes=sums[8],
                  unassigned_uav_ticks=sums[1], incumbent_illegal_clusters=sums[2],
                  incumbent_illegal_uav_ticks=sums[3], illegal_installations=len(invalid))
    for field in COUNT_FIELDS:
        check.compare("run_score_" + field, counts[field], log["scores"][field])
        check.compare("commit_score_" + field, counts[field], committed["scores"][field])
    current_outcomes = Counter(call["outcome"] for call in log["calls"])
    historic_path = Q64 / "raw" / "srv_test" / unit / (arm + "W_r1") / "result.json"
    historic = read_json(historic_path)
    hist_served = round(historic["summary"]["A_node"] * counts["evaluated_uav_ticks"])
    hist_migration = round(historic["summary"]["changed_per_tick"] * (STEPS-1))
    check.compare("native_identity", [historic["unit"], historic["arm"], historic["t_first"], historic["t_last"]],
                  [unit, arm, 1, STEPS])
    check.compare("native_trace_hash", historic["trace_sha256"], entry["trace_sha256"])
    check.compare("native_start_hash", historic["start"]["partition_sha256"], entry["start_sha256"])
    row = {key: entry[key] for key in ("unit", "trace", "batch", "motion", "N", "family", "degree", "block",
                                        "initial_covered", "trace_sha256", "start_sha256")}
    row.update(zip(("L", "U", "H"), constraint))
    row.update(arm=arm, cpu=log["cpu"], position=log["position"], **counts,
               raw_bytes=len(packed), raw_sha256=file_hash,
               raw_path=str(source.relative_to(FORMAL)), native_path=str(historic_path.relative_to(R2.parent)),
               native_served_uav_ticks=hist_served, native_migration=hist_migration,
               historic_server_wall_s=historic["wall_s"], frame_new_memberships=sums[9])
    row.update({f"calls_{outcome}": current_outcomes[outcome] for outcome in CALL_OUTCOMES})
    row.update(log["timings"])
    # Taken from the execution records for tables only. Queue/gate semantics are audited separately.
    row.update({k: log["scores"][k] for k in ("accepted_parts", "rejected_parts", "changed_parts",
                                            "tasks", "slow_tasks")})
    denom = counts["evaluated_uav_ticks"]
    row.update(served_pct=100*counts["served_uav_ticks"]/denom,
               unassigned_pct=100*counts["unassigned_uav_ticks"]/denom,
               incumbent_illegal_pct=100*counts["incumbent_illegal_uav_ticks"]/denom,
               migration_per_transition=counts["migration"]/(STEPS-1),
               native_served_pct=100*hist_served/denom,
               native_migration_per_transition=hist_migration/(STEPS-1),
               rejected_part_pct=(100*row["rejected_parts"]/row["changed_parts"] if row["changed_parts"] else 0.0))
    return row, metrics


def audit_trace(job):
    trace, entries, manifest = job
    check = Check(trace)
    rows = []
    metrics = []
    try:
        graph = Graph(check, manifest)
        for entry in entries:
            check.unit = unit = entry["unit"]
            check.arm = None
            check.compare("design_trace_hash", entry["trace_sha256"], graph.file_hash)
            path = Q64 / "raw" / "srv_start" / unit / "start_GL"
            start_meta = read_json(path / "start.json")
            part = (path / "partition.json").read_bytes()
            check.compare("source_start_hash", digest(part), entry["start_sha256"])
            check.compare("source_start_meta_hash", start_meta["partition_sha256"], entry["start_sha256"])
            check.compare("source_start_trace_hash", start_meta["trace_sha256"], graph.file_hash)
            check.compare("source_start_meta_identity", [start_meta["unit"], start_meta["arm"], start_meta["t"], start_meta["N"]],
                          [unit, "GL", 1, graph.n])
            check.validate("source_start_committed", (path / "start.committed").is_file())
            data = json.loads(part)
            check.compare("source_start_head_group_count", len(data["groups"]), len(data["heads"]))
            start = normalized(zip(data["groups"], data["heads"], strict=True))
            d, mask = graph.partition(start, check, 1, "start_GL")
            covered = mask.bit_count()
            check.compare("source_start_members", covered, entry["initial_covered"])
            check.compare("source_start_meta_members", covered, start_meta["clustered"])
            served, illegal_count, illegal_nodes = graph.score(1, d, tuple(entry["constraint"]))
            check.compare("source_initial_legal_clusters", illegal_count, 0)
            check.compare("source_initial_served", served, covered)
            check.counts["source_initial_clusters_scored"] += len(d)
            folder = FORMAL / "raw" / unit
            marker = read_json(folder / "complete.json")
            check.compare("commit_case", marker["case"], entry)
            check.compare("commit_order", marker["order"], entry["order"])
            check.compare("commit_arms", sorted(marker["arms"]), sorted(METHODS))
            check.compare("directory_method_files", sorted(p.stem[:-5] for p in folder.glob("*.json.gz")),
                          sorted(METHODS))
            for arm in METHODS:
                try:
                    row, frame_metrics = audit_method(entry, start, graph, arm, marker["arms"][arm], check)
                    check.compare("commit_cpu", row["cpu"], marker["cpu"])
                    rows.append(row)
                    metrics.append(frame_metrics)
                except Exception:
                    check.validate("exception_in_method", False, error=traceback.format_exc())
    except Exception:
        check.validate("exception_in_trace", False, error=traceback.format_exc())
    return rows, metrics, dict(check.counts), check.diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--traces", nargs="+")
    args = parser.parse_args()
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), (1 << 8) - 1):
            raise ctypes.WinError(ctypes.get_last_error())
    output = HERE if args.traces is None else HERE / "smoke"
    output.mkdir(exist_ok=True)
    cases = read_json(FORMAL / "design.json")
    check = Check(None)
    manifests = read_json(Q64 / "traces_manifest_test.json")["rows"]
    exclusion = read_json(Q64 / "config.json")["excluded"]
    manifest_admitted = {r["id"]: r for r in manifests if not all(r[k] == v for k, v in exclusion.items())}
    by_trace = defaultdict(list)
    for case in cases:
        by_trace[case["trace"]].append(case)
    expected_units = {f"{trace}-L{low}U{high}H{hops}" for trace in manifest_admitted for low, high, hops in CONSTRAINTS}
    found_units = [case["unit"] for case in cases]
    raw_folders = {p.name for p in (FORMAL / "raw").iterdir() if p.is_dir()}
    graph_archives = {p.stem for p in (FORMAL / "graphs").glob("*.npz")}
    check.compare("admitted_trace_count", len(manifest_admitted), 174)
    check.compare("design_case_count", len(cases), 522)
    check.compare("design_short_count", sum(c["batch"] == "short" for c in cases), 60)
    check.compare("design_remaining_count", sum(c["batch"] == "remaining" for c in cases), 462)
    check.compare("design_duplicate_count", len(found_units)-len(set(found_units)), 0)
    check.compare("design_missing_units", sorted(expected_units-set(found_units)), [])
    check.compare("design_extra_units", sorted(set(found_units)-expected_units), [])
    check.compare("raw_missing_units", sorted(expected_units-raw_folders), [])
    check.compare("raw_extra_units", sorted(raw_folders-expected_units), [])
    check.compare("graph_missing_archives", sorted(set(manifest_admitted)-graph_archives), [])
    check.compare("graph_extra_archives", sorted(graph_archives-set(manifest_admitted)), [])
    jobs = [(trace, entries, manifest_admitted[trace]) for trace, entries in sorted(by_trace.items())
            if args.traces is None or trace in args.traces]
    print(f"CHECKING traces={len(jobs)} workers={args.workers} output={output}", flush=True)
    row_count = 0
    metrics_all = []
    keys = []
    differences = Counter()
    trace_coverage = {}
    with (output/"dynamics_differences.jsonl").open("w", encoding="utf-8") as issues, \
            (output/"dynamics_recomputed_units.csv").open("w", newline="", encoding="utf-8") as tables:
        def write_issues(items):
            for issue in items:
                issues.write(json.dumps(issue, ensure_ascii=False, sort_keys=True)+"\n")
                differences[issue["category"]] += 1
            issues.flush()

        write_issues(check.diffs)
        all_checks = check.counts.copy()
        writer = None
        # Windows workers share the parent process affinity mask. Independent single-threaded
        # workers stay within the eight designated logical processors.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for number, (job, result) in enumerate(zip(jobs, pool.map(audit_trace, jobs), strict=True), 1):
                rows, metrics, counts, issues_here = result
                write_issues(issues_here)
                all_checks.update(counts)
                trace_coverage[job[0]] = counts
                if writer is None and rows:
                    timing_fields = {"context_wall_s", "fork_wall_s", "scoring_wall_s"}
                    columns = list(rows[0])
                    columns.extend(field for field in sorted(timing_fields) if field not in columns)
                    writer = csv.DictWriter(tables, fieldnames=columns)
                    writer.writeheader()
                if rows:
                    writer.writerows(rows)
                    tables.flush()
                row_count += len(rows)
                metrics_all.extend(metrics)
                keys.extend((r["unit"], r["arm"]) for r in rows)
                if number % 5 == 0 or number == len(jobs) or issues_here:
                    print(f"PROGRESS {number}/{len(jobs)} traces {row_count} runs {sum(differences.values())} differences",
                          f"{dict(Counter(d['category'] for d in issues_here)) if issues_here else ''}", flush=True)
    if metrics_all:
        np.savez_compressed(output/"dynamics_frame_metrics.npz", runs=np.asarray(keys),
                            fields=np.asarray(("served", "unassigned", "illegal_clusters", "illegal_nodes",
                                               "migration", "moved", "joined", "left", "reheads", "new_memberships")),
                            metrics=np.stack(metrics_all))
    summary = dict(traces=len(jobs), cases=sum(len(entries) for _, entries, _ in jobs), runs=row_count,
                   analysis_ticks=[1, STEPS], archived_graph_ticks=[0, STEPS], checks=dict(all_checks),
                   differences=dict(differences), differences_total=sum(differences.values()), coverage=trace_coverage)
    (output/"dynamics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n",
                                                encoding="utf-8")
    print(f"COMPLETE {row_count} runs {sum(differences.values())} differences {dict(differences)}", flush=True)
    return int(bool(differences))


if __name__ == "__main__":
    raise SystemExit(main())




"""Reconcile the published statistics against the independently recomputed run records."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path

for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / "formal" / "tables"
METHODS = ("Vs", "O1s", "O2s", "O3s", "TRrs", "LRc")
CONTROLS = tuple(arm for arm in METHODS if arm != "TRrs")
MOTIONS = ("M1", "M2")
SIZES = (100, 200, 400)
MEASURES = ("served_pct", "migration_per_transition", "solver_wall_s", "rejected_part_pct",
            "unassigned_pct", "incumbent_illegal_pct", "native_served_pct", "native_migration_per_transition")
SUM_COUNTS = (
    "served_uav_ticks", "evaluated_uav_ticks", "transitions", "migration", "moved", "joined", "left",
    "head_changes", "unassigned_uav_ticks", "incumbent_illegal_clusters", "incumbent_illegal_uav_ticks",
    "illegal_installations", "accepted_parts", "rejected_parts", "changed_parts", "tasks", "slow_tasks",
    "calls_installed", "calls_partial", "calls_rejected", "calls_noop", "calls_failed",
    "calls_cancelled", "calls_censored",
)
BOOTSTRAP_SEED = 6261221
BOOTSTRAP_REPLICATES = 10000


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def coerce(value):
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


class Reconcile:
    def __init__(self):
        self.checks = Counter()
        self.diffs = []
        self.max_deviation = defaultdict(float)

    def field(self, phase, table, key, field, calculated, archived):
        self.checks[(phase, table)] += 1
        if isinstance(calculated, float) and isinstance(archived, (float, int)):
            delta = abs(calculated-archived)
            tag = f"{phase}/{table}/{field}"
            self.max_deviation[tag] = max(self.max_deviation[tag], delta)
            equal = math.isclose(calculated, archived, rel_tol=1e-12, abs_tol=1e-10)
        else:
            equal = calculated == archived
        if not equal:
            self.diffs.append(dict(batch=phase, table=table, key=key, field=field,
                                   recomputed=calculated, published=archived))

    def table(self, phase, table, primary_key, recomputed):
        archived = {}
        for row in read_csv(TABLES/phase/(table+".csv")):
            row = {field: coerce(value) for field, value in row.items()}
            key = tuple(row[field] for field in primary_key)
            if key in archived:
                self.field(phase, table, key, "primary_key_unique", False, True)
            archived[key] = row
        rows = {}
        for row in recomputed:
            key = tuple(row[field] for field in primary_key)
            if key in rows:
                self.field(phase, table, key, "recomputed_primary_key_unique", False, True)
            rows[key] = row
        self.field(phase, table, (), "keys_missing_from_published", sorted(rows.keys()-archived.keys(), key=str), [])
        self.field(phase, table, (), "keys_missing_from_reconstruction", sorted(archived.keys()-rows.keys(), key=str), [])
        for key in rows.keys() & archived.keys():
            calculated, recorded = rows[key], archived[key]
            for field in recorded:
                self.field(phase, table, key, field, calculated.get(field, ""), recorded[field])


def paired_differences(rows_by_unit):
    deltas = []
    for unit, methods in rows_by_unit.items():
        benchmark = methods["TRrs"]
        for arm in CONTROLS:
            other = methods[arm]
            pair = {f: benchmark[f] for f in ("unit", "trace", "batch", "motion", "N", "L", "U", "H")}
            pair.update(control=arm, tr_raw=benchmark["raw_path"], control_raw=other["raw_path"])
            delta_served = benchmark["served_uav_ticks"] - other["served_uav_ticks"]
            delta_migration = benchmark["migration"] - other["migration"]
            native_served = benchmark["native_served_uav_ticks"] - other["native_served_uav_ticks"]
            native_migration = benchmark["native_migration"] - other["native_migration"]
            pair.update(served_uav_ticks_diff=delta_served, migration_diff=delta_migration,
                        served_diff_pp=100*delta_served/benchmark["evaluated_uav_ticks"],
                        migration_diff_per_transition=delta_migration/benchmark["transitions"],
                        solver_wall_s_diff=benchmark["solver_wall_s"]-other["solver_wall_s"],
                        native_served_diff_pp=100*native_served/benchmark["evaluated_uav_ticks"],
                        native_migration_diff_per_transition=native_migration/benchmark["transitions"],
                        served_reversal=(delta_served*native_served < 0),
                        migration_reversal=(delta_migration*native_migration < 0))
            deltas.append(pair)
    return deltas


def stats(rows, pairs):
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    strata_rows = defaultdict(list)
    strata_pairs = defaultdict(list)
    for row in rows:
        model, n = row["motion"], row["N"]
        strata[model, n][row["trace"]][row["arm"]].append(row)
        strata_rows[model, n, row["arm"]].append(row)
        strata_rows[model, "all", row["arm"]].append(row)
    for row in pairs:
        strata_pairs[row["motion"], row["N"], row["control"]].append(row)
        strata_pairs[row["motion"], "all", row["control"]].append(row)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    method_rows = []
    bootstrap_rows = []
    rank_rows = []
    for model in MOTIONS:
        averages = {}
        samples = {}
        trace_values = []
        for n in SIZES:
            traces = strata[model, n]
            values = []
            for trace in sorted(traces):
                group = []
                for arm in METHODS:
                    records = traces[trace][arm]
                    group.append(np.mean([[row[field] for field in MEASURES] for row in records], axis=0))
                values.append(group)
            measures = np.asarray(values)
            trace_values.append(measures)
            averages[n] = measures.mean(axis=0)
            selections = rng.integers(len(traces), size=(BOOTSTRAP_REPLICATES, len(traces)))
            samples[n] = measures[selections].mean(axis=1)
        averages["all"] = np.stack([averages[n] for n in SIZES]).mean(axis=0)
        samples["all"] = np.stack([samples[n] for n in SIZES]).mean(axis=0)
        all_traces = np.concatenate(trace_values)
        for n in ("all", *SIZES):
            est = averages[n]
            bs = samples[n]
            num_traces = len(all_traces) if n == "all" else len(strata[model, n])
            for m, arm in enumerate(METHODS):
                records = strata_rows[model, n, arm]
                totals = {k: sum(row[k] for row in records) for k in SUM_COUNTS}
                traj_equal = all_traces[:, m, 0].mean() if n == "all" else est[m, 0]
                method_rows.append(dict(motion=model, N=n, arm=arm, units=len(records), trajectories=num_traces,
                                        **dict(zip(MEASURES, map(float, est[m]), strict=True)), **totals,
                                        served_pct_trajectory_equal=float(traj_equal),
                                        served_pct_uav_time_weighted=100*totals["served_uav_ticks"]/totals["evaluated_uav_ticks"],
                                        reject_pct_all_changed_components=(100*totals["rejected_parts"]/totals["changed_parts"]
                                                                            if totals["changed_parts"] else 0.0),
                                        total_solver_wall_s=sum(row["solver_wall_s"] for row in records),
                                        total_solver_cpu_s=sum(row["solver_cpu_s"] for row in records),
                                        total_elapsed_wall_s=sum(row["elapsed_wall_s"] for row in records)))
                for metric, historic_metric, direction in ((0, 6, 1), (1, 7, -1)):
                    strict_value, native_value = float(est[m, metric]), float(est[m, historic_metric])
                    strict_rank = 1 + int(np.count_nonzero(direction*(est[:, metric]-strict_value) > 0))
                    native_rank = 1 + int(np.count_nonzero(direction*(est[:, historic_metric]-native_value) > 0))
                    rank_rows.append(dict(motion=model, N=n, metric=MEASURES[metric], arm=arm,
                                          strict_value=strict_value, strict_rank=strict_rank, native_value=native_value,
                                          native_rank=native_rank, rank_change=native_rank-strict_rank))
                if arm == "TRrs":
                    continue
                benchmark = METHODS.index("TRrs")
                records = strata_pairs[model, n, arm]
                summary = dict(motion=model, N=n, control=arm, units=len(records), trajectories=num_traces,
                               solver_wall_s_diff=float(est[benchmark, 2]-est[m, 2]))
                for metric, label, paired_integer, positive in (
                    (0, "served", "served_uav_ticks_diff", 1), (1, "migration", "migration_diff", -1)
                ):
                    field = ("served_diff_pp", "migration_diff_per_transition")[metric]
                    delta = float(est[benchmark, metric]-est[m, metric])
                    old_delta = float(est[benchmark, metric+6]-est[m, metric+6])
                    low, high = np.quantile(bs[:, benchmark, metric]-bs[:, m, metric], (0.025, 0.975))
                    delta_signs = Counter(int(row[paired_integer] > 0)-int(row[paired_integer] < 0) for row in records)
                    summary.update({field: delta, field+"_low95": float(low), field+"_high95": float(high),
                                    "native_"+field: old_delta, field+"_rank_reversal": delta*old_delta < 0,
                                    label+"_wins": delta_signs[positive], label+"_ties": delta_signs[0],
                                    label+"_losses": delta_signs[-positive],
                                    label+"_unit_reversals": sum(row[label+"_reversal"] for row in records)})
                bootstrap_rows.append(summary)
    return method_rows, bootstrap_rows, rank_rows


def main():
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), (1 << 8) - 1):
            raise ctypes.WinError(ctypes.get_last_error())
    check = Reconcile()
    rows = [{field: coerce(value) for field, value in row.items()}
            for row in read_csv(HERE/"dynamics_recomputed_units.csv")]
    grouped = defaultdict(dict)
    for row in rows:
        if not row["raw_path"] or not row["native_path"]:
            raise ValueError("Missing raw or original Q64 evidence path")
        grouped[row["unit"]][row["arm"]] = row
    paired = paired_differences(grouped)
    coverage = {}
    for phase in ("short", "all"):
        in_batch = [row for row in rows if phase == "all" or row["batch"] == phase]
        pair_batch = [row for row in paired if phase == "all" or row["batch"] == phase]
        methods, bootstrap, ranks = stats(in_batch, pair_batch)
        files = {
            "unit_methods": (("unit", "arm"), in_batch),
            "unit_paired_differences": (("unit", "control"), pair_batch),
            "motion_size_results": (("motion", "N", "arm"), methods),
            "motion_size_paired_bootstrap": (("motion", "N", "control"), bootstrap),
            "native_strict_rank_comparison": (("motion", "N", "metric", "arm"), ranks),
        }
        coverage[phase] = {table: len(data) for table, (_, data) in files.items()}
        for table, (keys, data) in files.items():
            check.table(phase, table, keys, data)
        published = json.loads((TABLES/phase/"metadata.json").read_bytes())
        expected = dict(phase=phase, cases=len({r["unit"] for r in in_batch}), runs=len(in_batch),
                        trajectory_bootstrap=dict(seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES,
                                                  sample_unit="trajectory", strata=["motion", "N"],
                                                  percentiles=[2.5, 97.5], interval="pointwise"))
        for field, value in expected.items():
            check.field(phase, "metadata", (), field, value, published[field])
    with (HERE/"statistics_differences.jsonl").open("w", encoding="utf-8") as output:
        for difference in check.diffs:
            output.write(json.dumps(difference, ensure_ascii=False, sort_keys=True)+"\n")
    checks = {"/".join(key): count for key, count in sorted(check.checks.items())}
    summary = dict(checked_rows=coverage, checked_values=checks, total_checked_values=sum(checks.values()),
                   maximum_absolute_numeric_difference=max(check.max_deviation.values(), default=0.0),
                   maximum_absolute_numeric_difference_by_field=dict(sorted(check.max_deviation.items())),
                   differences=len(check.diffs), differences_by_file=dict(Counter(
                       f'{d["batch"]}/{d["table"]}/{d["field"]}' for d in check.diffs)))
    (HERE/"statistics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("maximum_absolute_numeric_difference_by_field",)}, ensure_ascii=False))
    return int(bool(check.diffs))


if __name__ == "__main__":
    raise SystemExit(main())



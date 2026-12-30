from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

from common import Check, DRONES, ROOT, load, rows, write
import numpy as np
import psutil

SIZES = ("100", "200", "400")
MOTIONS = ("M1", "M2")
ARMS = ("TRrs", "LRc", "Vs", "O1s", "O2s", "O3s")
CONTROLS = ARMS[1:]
MEASURE = ("served_pct", "migration_per_transition", "solver_wall_s",
           "rejected_part_pct", "unassigned_pct", "incumbent_illegal_pct",
           "native_served_pct", "native_migration_per_transition")
DENOM = "evaluated_uav_ticks"
CONSTRAINTS = {(5, 10, 2), (8, 12, 3), (10, 20, 4)}
F = ROOT / "formal"
TABLES = F / "tables" / "all"

def signs(delta, favorable):
    return (sum(x*favorable > 0 for x in delta),
            sum(x == 0 for x in delta),
            sum(x*favorable < 0 for x in delta))

def collect(check):
    design = load(F / "design.json")
    units = {r["unit"]: r for r in design}
    assert len(design) == len(units) == 522
    assert Counter(x["batch"] for x in design) == {"short": 60, "remaining": 462}
    grid = defaultdict(set)
    for unit, r in units.items():
        assert unit == r["trace"] + "-L{}U{}H{}".format(*r["constraint"])
        grid[r["motion"], r["N"], r["trace"]].add(tuple(r["constraint"]))
    assert len(grid) == 174 and all(v == CONSTRAINTS for v in grid.values())
    assert Counter(k[:2] for k in grid) == {
        (m, n): k for m in MOTIONS for n,k in zip((100,200,400), (30,30,27))}
    published = rows(TABLES / "unit_methods.csv")
    assert len(published) == 3132
    assert len({(r["unit"], r["arm"]) for r in published}) == len(published)
    assert {r["unit"] for r in published} == units.keys()
    archive_names = {p.name for p in (F/"raw").iterdir() if p.is_dir()}
    assert archive_names == units.keys(), (archive_names - units.keys(), units.keys() - archive_names)
    commits = {unit: load(F/"raw"/unit/"complete.json") for unit in units}
    unit_groups = defaultdict(dict)
    score_keys = None
    for csv in published:
        unit, arm = csv["unit"], csv["arm"]
        case, commit = units[unit], commits[unit]
        assert commit["unit"] == unit and commit["case"] == case
        assert commit["order"] == case["order"] and set(commit["order"]) == set(ARMS)
        assert set(commit["arms"]) == set(ARMS) and 0 <= commit["cpu"] <= 11
        entry = commit["arms"][arm]
        assert Path(entry["path"]) == Path("raw")/unit/f"{arm}.json.gz"
        raw_files = {p.name for p in (F/"raw"/unit).iterdir() if p.is_file()}
        assert raw_files == {"complete.json"} | {f"{a}.json.gz" for a in ARMS}
        score = entry["scores"].copy()
        outcomes = score.pop("call_outcomes")
        measures = {**score, **{f"calls_{name}": outcomes.get(name,0) for name in
                                ("installed", "partial", "rejected", "noop", "failed", "cancelled", "censored")}}
        score_keys = list(measures)
        assert score[DENOM] == 300*case["N"] and score["transitions"] == 299
        assert score["migration"] == score["moved"] + score["joined"] + score["left"]
        assert score["changed_parts"] == score["accepted_parts"] + score["rejected_parts"]
        assert score["illegal_installations"] == 0
        assert score["tasks"] == sum(outcomes.values()), (unit, arm, score["tasks"], outcomes)
        for key in ("unit", "trace", "motion", "batch", "family", "trace_sha256", "start_sha256"):
            check.equal((key, unit, arm), case[key], csv[key])
        for key in ("N", "degree", "block", "initial_covered"):
            check.equal((key, unit, arm), case[key], csv[key])
        for key, v in zip(("L", "U", "H"), case["constraint"]):
            check.equal((key, unit, arm), v, csv[key])
        for key, v in {**measures, **entry["timings"], "cpu": commit["cpu"],
                       "position": commit["order"].index(arm), "raw_path": entry["path"],
                       "raw_sha256": entry["sha256"], "raw_bytes": entry["bytes"]}.items():
            check.equal((key, unit, arm), v, csv[key])
        check.equal(("raw_size_on_disk", unit, arm), entry["bytes"], (F / entry["path"]).stat().st_size)
        native = load(DRONES / csv["native_path"])
        assert (native["unit"], native["arm"], native["trace"], native["trace_sha256"],
                native["start"]["partition_sha256"], native["t_first"], native["t_last"]) == (
                unit, arm, case["trace"], case["trace_sha256"], case["start_sha256"], 1, 300)
        old_served = round(native["summary"]["A_node"] * score[DENOM])
        old_migration = round(native["summary"]["changed_per_tick"] * score["transitions"])
        check.equal(("native_archive_served_ratio", unit, arm), old_served / score[DENOM], native["summary"]["A_node"], 1e-12)
        check.equal(("native_archive_migration_ratio", unit, arm), old_migration / score["transitions"], native["summary"]["changed_per_tick"], 1e-12)
        fields = {"served_pct": 100*score["served_uav_ticks"]/score[DENOM],
                  "migration_per_transition": score["migration"]/score["transitions"],
                  "rejected_part_pct": 100*score["rejected_parts"]/max(1,score["changed_parts"]),
                  "unassigned_pct": 100*score["unassigned_uav_ticks"]/score[DENOM],
                  "incumbent_illegal_pct": 100*score["incumbent_illegal_uav_ticks"]/score[DENOM],
                  "native_served_pct": 100*old_served/score[DENOM],
                  "native_migration_per_transition": old_migration/score["transitions"],
                  "native_served_uav_ticks": old_served, "native_migration": old_migration,
                  "historic_server_wall_s": native["wall_s"]}
        for key, v in fields.items():
            check.equal((key, unit, arm), v, csv[key])
        identity = {k: csv[k] for k in ("unit", "trace", "batch", "motion", "N", "L", "U", "H", "arm", "raw_path")}
        unit_groups[unit][arm] = {**identity, **measures, **entry["timings"], **fields}
    assert all(set(group) == set(ARMS) for group in unit_groups.values())
    return unit_groups, score_keys

def calculate_pairs(units):
    pair = []
    for group in units.values():
        a = group["TRrs"]
        for arm in CONTROLS:
            b = group[arm]
            ds = a["served_uav_ticks"] - b["served_uav_ticks"]
            dm = a["migration"] - b["migration"]
            ds0 = a["native_served_uav_ticks"] - b["native_served_uav_ticks"]
            dm0 = a["native_migration"] - b["native_migration"]
            pair.append({**{k: a[k] for k in ("unit", "trace", "batch", "motion", "N", "L", "U", "H")},
                "control": arm, "served_diff_pp": 100*ds/a[DENOM], "served_uav_ticks_diff": ds,
                "migration_diff_per_transition": dm/299, "migration_diff": dm,
                "solver_wall_s_diff": a["solver_wall_s"] - b["solver_wall_s"],
                "native_served_diff_pp": 100*ds0/a[DENOM],
                "native_migration_diff_per_transition": dm0/299,
                "served_reversal": ds*ds0 < 0, "migration_reversal": dm*dm0 < 0,
                "tr_raw": a["raw_path"], "control_raw": b["raw_path"]})
    return pair

def summarize(units, pairs, score_keys):
    all_rows = [r for group in units.values() for r in group.values()]
    metric_names = ("served_diff_pp", "migration_diff_per_transition", "solver_wall_s_diff")
    old_metric_names = ("native_served_diff_pp", "native_migration_diff_per_transition")
    traces = defaultdict(list)
    paired_traces = defaultdict(list)
    for row in all_rows:
        traces[row["motion"], row["N"], row["arm"], row["trace"]].append(row)
    for row in pairs:
        paired_traces[row["motion"], row["N"], row["control"], row["trace"]].append(row)
    rng = np.random.default_rng(6261221)
    population, draw = {}, {}
    for m, n in product(MOTIONS, SIZES):
        ids = sorted({r["trace"] for r in all_rows if (r["motion"], r["N"]) == (m, n)})
        population[m,n] = ids
        draw[m,n] = rng.integers(len(ids), size=(10_000,len(ids)))
    summary, deltas, ranks, timing = [], [], [], []
    for m,n in product(MOTIONS, ("all", *SIZES)):
        sizes = SIZES if n == "all" else (n,)
        armpoints = {}
        for arm in ARMS:
            groups = [[traces[m,s,arm,t] for t in population[m,s]] for s in sizes]
            per_size = [{key: fmean(fmean(r[key] for r in trace) for trace in group)
                         for key in MEASURE} for group in groups]
            point = {key: fmean(g[key] for g in per_size) for key in MEASURE}
            armpoints[arm] = point
            flat = [r for group in groups for trace in group for r in trace]
            totals = {key: sum(r[key] for r in flat) for key in score_keys}
            if n == "all":
                assert totals[DENOM] == 17_820_000 and len(flat) == 261
            summary.append({"motion": m, "N": n, "arm": arm, "units": len(flat),
                            "trajectories": sum(map(len,groups)), **point, **totals,
                            "served_pct_trajectory_equal": fmean(fmean(r["served_pct"] for r in t)
                                                                for group in groups for t in group),
                            "served_pct_uav_time_weighted": 100*totals["served_uav_ticks"]/totals[DENOM],
                            "reject_pct_all_changed_components": 100*totals["rejected_parts"]/max(1,totals["changed_parts"]),
                            **{f"total_{k}": sum(r[k] for r in flat)
                               for k in ("solver_wall_s","solver_cpu_s","elapsed_wall_s")}})
        for m1,m0,direction in zip(MEASURE[:2],MEASURE[6:],(1,-1)):
            for arm, point in armpoints.items():
                strict_rank = 1 + sum(direction*(x[m1] - point[m1]) > 0 for x in armpoints.values())
                native_rank = 1 + sum(direction*(x[m0] - point[m0]) > 0 for x in armpoints.values())
                ranks.append({"motion":m,"N":n,"metric":m1,"arm":arm,
                              "strict_value":point[m1],"strict_rank":strict_rank,
                              "native_value":point[m0],"native_rank":native_rank,
                              "rank_change":native_rank - strict_rank})
        for arm in CONTROLS:
            groups = [[paired_traces[m,s,arm,t] for t in population[m,s]] for s in sizes]
            flat = [r for group in groups for trace in group for r in trace]
            q = {"motion":m,"N":n,"control":arm,"units":len(flat),"trajectories":sum(map(len,groups))}
            res = dict(q)
            for i,col in enumerate(metric_names):
                size_means = [np.array([fmean(r[col] for r in trace) for trace in group]) for group in groups]
                estimates = np.array([means[draw[m,s]].mean(axis=1) for s,means in zip(sizes,size_means)]).mean(axis=0)
                point = fmean(map(fmean, size_means))
                lo, hi = map(float, np.quantile(estimates,[.025,.975]))
                res[col] = point
                if i == 2:
                    w,t,l = signs([r[col] for r in flat],-1)
                    timing.append({**q, col:point, col+"_low95":lo, col+"_high95":hi,
                                   "solver_time_wins":w,"solver_time_ties":t,"solver_time_losses":l})
                    continue
                alias, count, direction = (("served","served_uav_ticks_diff",1),
                                           ("migration","migration_diff",-1))[i]
                old_col = old_metric_names[i]
                old_point = fmean(fmean(fmean(r[old_col] for r in trace) for trace in g) for g in groups)
                w,t,l = signs([r[count] for r in flat],direction)
                res.update({col+"_low95":lo,col+"_high95":hi,old_col:old_point,col+"_rank_reversal":point*old_point<0,
                            alias+"_wins":w,alias+"_ties":t,alias+"_losses":l,
                            alias+"_unit_reversals":sum(r[alias+"_reversal"] for r in flat)})
            deltas.append(res)
    return summary, deltas, ranks, timing

def main():
    psutil.Process().cpu_affinity([12])
    check = Check()
    units, score_keys = collect(check)
    pairs = calculate_pairs(units)
    check.tables(pairs, rows(TABLES / "unit_paired_differences.csv"), ("unit","control"))
    summary, deltas, ranks, timing = summarize(units,pairs,score_keys)
    for name, data, fields in (
        ("motion_size_results", summary, ("motion","N","arm")),
        ("motion_size_paired_bootstrap", deltas, ("motion","N","control")),
        ("native_strict_rank_comparison", ranks, ("motion","N","metric","arm")),
    ):
        write("e2_" + name + ".csv", data)
        check.tables(data, rows(TABLES / (name + ".csv")), fields)
    write("e2_solver_wall_time_intervals.csv", timing)
    check.finish("e2_diff.json", {"units": len(units), "runs": sum(map(len,units.values())),
                                 "unit_pairs":len(pairs), "recomputed_CI_rows":len(deltas),
                                 "added_solver_CI_rows":len(timing)})

if __name__ == "__main__":
    main()

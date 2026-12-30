'''Offline verification of numeric results archived with the UAV clustering study.'''
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DL = "代码文件/实验项目/BHCM_v10_实验"
R1 = "R1_本地补充实验_20261221"
STRESS = "R1_闭环与400架压力_本地补实验_20261221"
R2 = "R2_六法严格闭环"
FORM = R2 + "/formal"
SIZES = ("100", "200", "400")
MOTIONS = ("M1", "M2")
SIX = {"TRrs": "TRrs", "LRc": "LRc", "VMaSC-A": "Vs", "DSWCA": "O1s",
       "CWCA-A": "O2s", "FWCA-A": "O3s"}
OLD = {"TRrs": "TRrs", "TR": "TR", "LRc": "LRc", "R0": "R0", "R-s": "Rf64",
       "Every 10 s": "Rp10", "Every 30 s": "Rp30"}
for label, arm in SIX.items():
    if label not in OLD:
        OLD[label + ", same"] = arm
        OLD[label + ", own"] = arm.removesuffix("s")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Source:
    '''Open only the specified data tree, or only ZIP members. Never follow external paths.'''
    def __init__(self, root, assets, stack):
        self.members = {}
        self.root = root.resolve() if root else None
        if assets:
            archives = sorted(assets.glob("*.zip"))
            require(archives, f"No data ZIP files in {assets}")
            for archive in archives:
                z = stack.enter_context(zipfile.ZipFile(archive))
                for info in z.infolist():
                    if not info.is_dir():
                        self.members.setdefault(info.filename, []).append((z, info))

    def read(self, path):
        path = path.replace("\\", "/")
        require(not path.startswith("/") and ".." not in path.split("/") and ":" not in path,
                f"Invalid relative path {path}")
        if self.root is not None:
            file = (self.root / path).resolve()
            require(file.is_relative_to(self.root), "Path escapes the data root")
            return file.read_bytes()
        entries = self.members.get(path, [])
        if not entries:
            raise FileNotFoundError(f"Missing ZIP member {path}")
        require(len(entries) == 1, f"Duplicate ZIP member {path}")
        z, info = entries[0]
        return z.read(info)

    def json(self, path):
        return json.loads(self.read(path))

    def rows(self, path):
        return list(csv.DictReader(io.StringIO(self.read(path).decode("utf-8-sig"))))


class Results:
    def __init__(self):
        self.data = {}

    def put(self, table, row, **fields):
        for field, value in fields.items():
            key = table, row, field
            require(key not in self.data, f"Duplicate result {key}")
            self.data[key] = float(value)

    def check(self, output):
        with (HERE / "table_reference.csv").open(encoding="utf-8", newline="") as f:
            items = list(csv.DictReader(f))
        counts, failed, report = Counter(), [], []
        keys = {(int(x["table"]), x["row"], x["field"]) for x in items}
        require(len(items) == len(keys) == 597 and keys == set(self.data),
                "Unexpected table coverage or duplicate reference cells")
        for x in items:
            key = int(x["table"]), x["row"], x["field"]
            value, target = self.data[key], x["printed"]
            places = len(target.partition(".")[2])
            eps = 0.5 * 10 ** (-places) + 1e-11 if places else 0
            ok = math.isfinite(value) and abs(value - float(target)) <= eps
            counts[key[0]] += int(ok)
            if not ok:
                failed.append(f"{key}: {value} vs {target}")
            report.append((*key, target, f"{value:.12g}", "pass" if ok else "mismatch"))
        if output:
            with output.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["table", "row", "field", "printed", "computed", "status"])
                w.writerows(report)
        for k, n in sorted(Counter(key[0] for key in keys).items()):
            print(f"Table {k}: {counts[k]}/{n}")
        require(not failed, f"{len(failed)} differences. First examples: " + ", ".join(failed[:4]))


def static(src, out):
    counts = src.json(DL + "/Q54_统一测试集补跑/summary/static.json")["counts"]
    for n in (*SIZES, "500"):
        out.put(2, n, **counts[n])
    summary = src.rows(R2 + "/offline/static_summary.csv")
    for r in summary:
        if r["opponent"] != "G" or r["budget"] not in ("1s", "30s"):
            continue
        b = r["budget"]
        v = {"paired": r["common_target_legal"], "deltaJ": r["mean_delta_j"],
             "deltaJ:lo": r["mean_delta_j_lo"], "deltaJ:hi": r["mean_delta_j_hi"]}
        if b == "1s":
            v.update({"B3E+": r["alg1_target_legal"], "G": r["opponent_target_legal"]})
        out.put(2, r["N"], **{b + ":" + k: x for k, x in v.items()})
    for batch in ("Q51_静态分簇最优差距与簇数敏感性", "Q53_400与500架精确模型度量"):
        stats = src.json(f"{DL}/{batch}/summary/formal.json")
        groups = {n + " All": r for n, r in stats["by_size"].items()}
        if batch.startswith("Q53"):
            groups.update({k[1:].replace("-", " "): v for k, v in stats["by_constraint"].items()})
        for label, r in groups.items():
            exact = r["exact"]
            a = r["arms"]["B3E+"]
            d = a["delta"]
            proven = exact["proven_within"]["600"] if "proven_within" in exact else exact["proven_n"]
            out.put(3, label, instances=exact["n"], proven=proven,
                    proven_pct=100*proven/exact["n"], feasible=a["legal_n"],
                    gap=d["mean"], lo=d["lo"], hi=d["hi"])
            if "exact30" in r:
                s = r["exact30"]["states"]
                out.put(3, label, optimal=s["optimal"], feasible_only=s["feasible"], none_found=s["timeout"])


def original_policies(src, out):
    levels = src.json(DL + "/Q65_TRrs测试批离线读数/summary/q65.json")["A2"]["levels"]
    runs = src.rows(R2 + "/offline/compliance_runs.csv")
    require(len(runs) == len({r["run_id"] for r in runs}) == 7830, "Expected 7830 distinct original-policy runs")
    totals = defaultdict(Counter)
    for r in runs:
        t = totals[r["arm"], r["motion"], r["N"]]
        t["ok"] += int(r["numerator"])
        t["all"] += int(r["denominator"])
        t["units"] += 1
    for method, arm in OLD.items():
        both = Counter()
        for motion in MOTIONS:
            groups = [totals[arm, motion, n] for n in SIZES]
            require([g["units"] for g in groups] == [90, 90, 81], f"Missing cells for {method} {motion}")
            values = [100*g["ok"]/g["all"] for g in groups]
            equal = mean(values)
            level = levels[arm][motion]["ew"]
            t = sum(groups, Counter())
            both.update(t)
            out.put(4, method, **{motion + ":" + k: v for k, v in
                    zip((*SIZES, "equal", "lo", "hi"), [*values, equal, level["lo"], level["hi"]])})
            # Three constraint groups for each trace, hence proportional to trace count.
            traces = sum(g["units"]*v for g, v in zip(groups, values)) / t["units"]
            out.put(5, method, **{motion+":sizes": equal, motion+":traces": traces,
                                   motion+":node_time": 100*t["ok"]/t["all"]})
        out.put(5, method, **{"M1+M2:node_time": 100*both["ok"]/both["all"]})
    for r in src.rows(R1 + "/timing.csv"):
        if r["arm"] == "TRrs":
            require(int(r["samples"]) == 5, "Unexpected timing sample count")
            out.put(6, r["motion"] + " " + r["N"], **{k: r[k] for k in
                    ("topology", "head", "split", "region", "controller", "solver", "total")})


def feedback(src, out):
    rows = src.rows(FORM + "/tables/all/unit_methods.csv")
    require(len(rows) == len({(r["unit"], r["arm"]) for r in rows}) == 3132,
            "Expected 3132 distinct unit/method rows")
    units = defaultdict(set)
    groups = defaultdict(list)
    for r in rows:
        units[r["unit"]].add(r["arm"])
        groups[r["motion"], r["N"], r["arm"]].append(r)
    require(len(units) == 522 and all(a == set(SIX.values()) for a in units.values()), "Incomplete method set")
    paired = {(r["motion"], r["N"], r["control"]): r for r in
              src.rows(FORM + "/tables/all/motion_size_paired_bootstrap.csv")}
    for motion, scope in [("M1", "all"), ("M2", "all"), ("M2", "400")]:
        sizes = SIZES if scope == "all" else (scope,)
        for method, arm in SIX.items():
            if scope == "400" and arm not in ("TRrs", "LRc"):
                continue
            subsets = [groups[motion, n, arm] for n in sizes]
            for n, group in zip(sizes, subsets):
                traces = Counter(x["trace"] for x in group)
                require(len(traces) == (27 if n == "400" else 30) and set(traces.values()) == {3},
                        "Invalid trace or constraint count")
            def weighted(fn):
                return mean(mean(fn(x) for x in g) for g in subsets)
            a = weighted(lambda x: 100*int(x["served_uav_ticks"])/int(x["evaluated_uav_ticks"]))
            mig = weighted(lambda x: float(x["migration"])/int(x["transitions"]))
            wall = weighted(lambda x: float(x["solver_wall_s"]))
            row = f"{motion} {scope} {method}"
            out.put(7, row, served=a, migration=mig, solver_wall_s=wall)
            if arm == "TRrs":
                ref_a, ref_mig = a, mig
                continue
            p = paired[motion, scope, arm]
            for field, gap in [("served_diff_pp", ref_a-a),
                               ("migration_diff_per_transition", ref_mig-mig)]:
                out.put(7, row, **{field: gap, field+"_low95": p[field+"_low95"],
                                   field+"_high95": p[field+"_high95"]})
    tasks = src.rows(R2 + "/audit/feedback/tr_rebuild_metadata_tasks.csv")
    tally = Counter(r["outcome"] for r in tasks)
    require(tally == Counter(installed=175, partial=22, rejected=122, censored=3), "Unexpected rebuild counts")
    print("Rebuilds: 322 launched, 319 settled, 197 changed membership.")
    return rows


def figure8(src):
    reference = json.loads((HERE / "fig8_reference.json").read_bytes())
    rows = src.rows(STRESS + "/stress_windows.csv")
    for method in ["TRrs", "LRc"]:
        for mode in ["base", "strong"]:
            lookup = [r for r in rows if r["arm"] == method and r["motion"] == "M2"
                      and r["profile"] == mode and r["phase"] == "on"]
            require(len(lookup) == len({r["case"] for r in lookup}) == 6, "Expected six obstruction traces")
            curves = []
            for r in lookup:
                path = f"{STRESS}/stress_raw/{r['case']}/{method}_{mode}.json.gz"
                served = json.loads(gzip.decompress(src.read(path)))["served"]
                require(len(served) == 1200, "Expected 1200 steps for Figure 8")
                curves.append([mean(served[i:i+30])/4 for i in range(0, 1200, 30)])
            expected, bar = reference[method + "-" + mode]
            obs = [mean(group) for group in zip(*curves)]
            require(len(expected) == len(obs) == 40 and all(abs(a-b)<1e-9 for a,b in zip(obs, expected)),
                    f"Compliance curve mismatch: {method} {mode}")
            require(abs(mean(float(r["migration"]) for r in lookup)-bar)<1e-9, "Migration bar mismatch")
    print("Figure 8: 160 curve values from original-policy records and 4 bars from window summaries match.")


def check_raw(src, rows):
    tasks = src.json(FORM + "/design.json")
    require(len(tasks) == 522 and len({r["trace"] for r in tasks}) == 174, "Unexpected design")
    by_pair = {(r["unit"], r["arm"]): r for r in rows}
    checked = set()
    for task in tasks:
        u = task["unit"]
        complete = src.json(f"{FORM}/raw/{u}/complete.json")
        require(complete["case"] == task and set(complete["arms"]) == set(SIX.values()), f"Incomplete {u}")
        for arm, info in complete["arms"].items():
            rec = by_pair[u, arm]
            payload = src.read(f"{FORM}/raw/{u}/{arm}.json.gz")
            require(len(payload) == info["bytes"] and
                    hashlib.sha256(payload).hexdigest() == rec["raw_sha256"] == info["sha256"],
                    f"Log digest mismatch: {u} {arm}")
            gzip.decompress(payload)
            checked.add((u, arm))
    require(checked == set(by_pair), "Mismatch between design and run table")
    print("Formal logs: 3132/3132 byte lengths, compressed SHA-256 and gzip integrity checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--assets", type=Path, help="Directory of data ZIPs, used without extraction")
    sources.add_argument("--data-root", type=Path, help="Directory of extracted data (default: reproduction)")
    parser.add_argument("--check-logs", action="store_true", help="Verify all 3132 formal feedback logs")
    parser.add_argument("--csv", type=Path, help="Optional output file for the numeric comparisons")
    args = parser.parse_args()
    root = None if args.assets else args.data_root or HERE.parent / "reproduction"
    results = Results()
    with ExitStack() as stack:
        source = Source(root, args.assets, stack)
        static(source, results)
        original_policies(source, results)
        records = feedback(source, results)
        results.check(args.csv)
        figure8(source)
        if args.check_logs:
            check_raw(source, records)
    print("All requested checks passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(f"Validation failed: {exc}")

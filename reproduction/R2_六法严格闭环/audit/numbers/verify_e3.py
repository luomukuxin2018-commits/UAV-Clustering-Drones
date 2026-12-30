import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import lcm

from common import Check, DRONES, PROJECT, ROOT, index, load, rows, write
import numpy as np
import psutil

Q64 = next(PROJECT.glob("Q64_*"))
RAW = Q64 / "server_pull/all/raw/srv_test"
SOURCE = ROOT / "offline"
R1 = DRONES / "R1_本地补充实验_20261221" / "weights.csv"
SIZES, MOTIONS, WEIGHTS = (100,200,400), ("M1","M2"), ("sizes","traces","node_time")
CROSS = ("motion", "weight", "arm")

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def get_plan():
    manifest_file = Q64 / "traces_manifest_test.json"
    manifest = load(manifest_file)
    mh = digest(manifest_file)
    assert mh == (Q64/"manifest_sha256.txt").read_text().strip()
    config_file = Q64 / "config.json"
    config = load(config_file)
    arms = config["arms"]
    assert len(arms) == 15
    ids = {r["id"]:r for r in manifest["rows"]}
    assert len(ids) == len(manifest["rows"]) == 180
    excluded = {k for k,v in ids.items() if config["excluded"].items() <= v.items()}
    kept = {k:v for k,v in ids.items() if k not in excluded}
    assert len(excluded) == 6
    assert Counter((v["mobility"],v["N"]) for v in kept.values()) == {
        (m,n):k for m in MOTIONS for n,k in zip(SIZES,(30,30,27))}
    cons = [tuple(c) for c in manifest["constraints"]]
    assert len(cons) == len(set(cons)) == 3
    plan = load(RAW/"plan.json")
    assert (plan["phase"],plan["tag"],plan["config_sha256"]) == ("test","srv_test",digest(config_file))
    launch = load(RAW/"launch_summary.json")
    assert launch["exit_code"] == 0 and launch["runs_done"] == launch["total"] == 7830
    assert not any(launch[k] for k in ("stopped","start_gate","monitor_dead","voids","missing","failures","unjudged"))
    assert load(RAW/"hash_check.json")["passed"]
    full = {}
    for (trace,spec), c, (arm,params) in product(kept.items(),cons,arms.items()):
        unit = trace + "-L{}U{}H{}".format(*c)
        full[unit + "/" + arm + "W_r1"] = (unit,spec,c,arm,params.get("start") == "GL")
    indexed_plan = index(plan["tasks"], ("id",))
    assert indexed_plan.keys() == {(k,) for k in full}
    for k,(unit,v,c,a,_) in full.items():
        row = indexed_plan[k,]
        assert (row["kind"], row["unit"], row["run"], row["rep"], row["N"], row["mob"], row["cons"]) == (
            "run", unit, a+"W", 1, v["N"],v["mobility"],list(c))
    return kept,arms,full,mh,digest(config_file)

def audit_archive(k, expected, mh, ch, start_cache):
    unit,spec,c,a,uses_gl = expected
    folder = RAW/k
    result = load(folder/"result.json")
    committed = load(folder/"committed.json")
    assert (committed["unit"],committed["run"],committed["rep"]) == (unit,a+"W",1)
    assert (result["unit"],result["run"],result["rep"],result["arm"],result["mode"],result["t_first"],
            result["t_last"],result["mobility"],result["N"],result["L"],result["U"],result["H"],
            result["trace"],result["trace_sha256"],result["manifest_sha256"],result["config_sha256"]) == (
            unit,a+"W",1,a,"W",1,300,spec["mobility"],spec["N"],*c,spec["id"],spec["sha256"],mh,ch)
    assert not result["void"]["void"] and not result["excluded"]
    if uses_gl:
        if unit not in start_cache:
            startdir = folder.parent/"start_GL"
            start = load(startdir/"start.json")
            assert (start["unit"],start["trace_sha256"],start["arm"],start["t"]) == (
                unit,spec["sha256"],"GL",1)
            start_cache[unit] = digest(startdir/"partition.json")
            assert start_cache[unit] == start["partition_sha256"]
        assert result["start"]["arm"] == "GL"
        assert result["start"]["partition_sha256"] == start_cache[unit]
    else:
        assert (result.get("start") or {}).get("arm") != "GL"
    path = folder/"archive.npz"
    with np.load(path,allow_pickle=False) as data:
        masks = data["served"]
    n = spec["N"]
    width = (n+7)//8
    assert masks.shape == (301,width) and masks.dtype == np.uint8
    # The row bytes are big-endian. Count set bits after dropping right padding.
    frames = [(int.from_bytes(row,"big") >> (width*8-n)).bit_count() for row in masks]
    count = sum(frames[1:])
    assert abs(count/(n*300) - result["summary"]["A_node"]) <= 1e-12
    return {"run_id":k,"numerator":count,"excluded_frame0_count":frames[0],"denominator":n*300,
            "start_partition_sha256":start_cache[unit] if uses_gl else ""}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([13])
    check = Check()
    kept, arms, plan, mh, ch = get_plan()
    actual = rows(SOURCE/"compliance_runs.csv")
    a_index = index(actual,("run_id",))
    assert len(actual) == 7830 and a_index.keys() == {(k,) for k in plan}
    assert len({row["archive"] for row in actual}) == len(actual)
    formal = rows(ROOT/"formal/tables/all/unit_methods.csv")
    assert len(formal)==3132
    formal_keys = {(r["unit"],r["arm"]) for r in formal}
    assert len(formal_keys)==3132
    strict_arms = {r["arm"] for r in formal}
    assert formal_keys == {(u,a) for u,_,_,a,_ in plan.values() if a in strict_arms}
    for r in formal:
        k = r["unit"] + "/" + r["arm"] + "W_r1"
        historical = a_index[k,]
        assert historical["start"]=="GL"
        for offline,strict in (("numerator","native_served_uav_ticks"),
                               ("denominator","evaluated_uav_ticks"),
                               ("trace_sha256","trace_sha256"),
                               ("start_partition_sha256","start_sha256")):
            check.equal(("E2_Q64_" + offline,k),historical[offline],r[strict])
    sampled_trace_ids = set()
    for m,n in product(MOTIONS,SIZES):
        candidates = sorted((k for k,v in kept.items() if (v["mobility"],v["N"])==(m,n)),
                            key=lambda k: sha256(("independent-Q64-audit-20261224/"+k).encode()).digest())
        special = "test-q64-m2-n400-gauss_clusters-d12-i000"
        pick = candidates[:3]
        if special in candidates and special not in pick:
            pick[-1] = special
        sampled_trace_ids.update(pick)
    assert len(sampled_trace_ids) == 18
    baseline = defaultdict(lambda: [0,0])
    checked_archives = []
    start_cache = {}
    for k in sorted(plan):
        expected = plan[k]
        unit,trace,(l,u,h),arm,uses_gl = expected
        a = a_index[k,]
        n,m = trace["N"],trace["mobility"]
        expected_fields = {"unit":unit,"trace":trace["id"],"motion":m,"N":n,"L":l,"U":u,"H":h,
                           "arm":arm,"start":"GL" if uses_gl else "own","trace_sha256":trace["sha256"],
                           "t_first":1,"t_last":300,"denominator":n*300,
                           "archive":(RAW/k/"archive.npz").relative_to(DRONES).as_posix()}
        for col,val in expected_fields.items():
            check.equal((col,k),val,a[col])
        num,den = int(a["numerator"]), int(a["denominator"])
        assert 0 <= num <= den and 0 <= int(a["excluded_frame0_count"]) <= n
        cell = baseline[m,arm,n]
        cell[0] += num
        cell[1] += den
        if args.full or trace["id"] in sampled_trace_ids:
            raw = audit_archive(k, expected, mh, ch, start_cache)
            for col, val in raw.items():
                check.equal(("raw_"+col,k),val,a[col])
            checked_archives.append({**raw,"motion":m,"N":n,"L":l,"U":u,"H":h,"arm":arm,"trace":trace["id"]})
            if len(checked_archives)%1000 == 0:
                print(f"{len(checked_archives)}/7830 Q64 archives",flush=True)
    assert len(checked_archives) == (7830 if args.full else 810)
    estimates = {}
    for m,w,a in product((*MOTIONS,"M1+M2"),WEIGHTS,arms):
        modelset = [m] if m in MOTIONS else MOTIONS
        tally = {n: [sum(baseline[model,a,n][c] for model in modelset) for c in (0,1)] for n in SIZES}
        for n,k in zip(SIZES,(30,30,27)):
            assert tally[n][1] == k*len(modelset)*3*n*300
        common_den = lcm(*(tally[n][1] for n in SIZES))
        multiplier = {n: {"sizes":common_den//tally[n][1],"traces":400//n,"node_time":1}[w] for n in SIZES}
        num,den = (sum(tally[n][j]*multiplier[n] for n in SIZES) for j in (0,1))
        if w == "node_time":
            assert den == 17_820_000*len(modelset)
        value = Fraction(100*num,den)
        estimates[m,w,a] = (value,{"motion":m,"weight":w,"arm":a,
                                  "numerator":num,"denominator":den,"value_pct":float(value),
                                  **{f"{field}_N{n}":v for n in SIZES for field,v in
                                     zip(("numerator","denominator","count_multiplier"),(*tally[n],multiplier[n]))}})
    reference = index(rows(R1),CROSS)
    assert len(reference)==90 and reference.keys()=={k for k in estimates if k[0] in MOTIONS}
    results = []
    for k,(value,tally) in estimates.items():
        m,w,a = k
        diff = float(estimates[m,w,"TRrs"][0] - value)
        r1 = reference.get(k)
        refvalue = float(r1["value"]) if r1 else None
        refdiff = float(r1["TRrs_minus_arm"]) if r1 else None
        if r1:
            check.equal(("separate_R1_point",*k),float(value),refvalue,1e-11)
            check.equal(("separate_R1_delta",*k),diff,refdiff,1e-11)
        results.append({**tally,"TRrs_minus_arm_pp":diff,"R1_value_pct":refvalue,
                        "difference_pp":float(value)-refvalue if r1 else None,
                        "R1_TRrs_minus_arm_pp":refdiff,"difference_of_delta_pp":diff-refdiff if r1 else None})
    check.tables(results,rows(SOURCE/"compliance_weights.csv"),CROSS)
    write("e3_q64_weights.csv",results)
    if not args.full:
        write("e3_q64_archives_sample.csv",checked_archives)
    check.finish("e3_diff_full.json" if args.full else "e3_diff.json",
                 {"plan_tasks":len(plan),"e2_q64_cross_checked":len(formal),"recomputed_estimates":len(results),"r1_estimates":len(reference),
                  "archive_bitmasks_reviewed":len(checked_archives),"stratified_sample_traces":sorted(sampled_trace_ids)})

if __name__ == "__main__":
    main()

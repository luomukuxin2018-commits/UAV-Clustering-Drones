from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import product
from math import isfinite
from statistics import fmean
import json

from common import Check, DRONES, PROJECT, ROOT, index, load, rows, write
import numpy as np
import psutil
from scipy.special import ndtr, ndtri

Q54 = next(PROJECT.glob("Q54_*"))
BASELINE = ("J2","G","J2q21")
ALGORITHM = "B3E+"
ARMS = (ALGORITHM,*BASELINE)
STATIC = ROOT/"offline"
KEYS = ("id","graph","N","L","U","H","Kstar","family","block","target_degree")
BUDGETS = ("1s","30s","tau7_vs_30s","tau7_same_cutoff_diagnostic")
PARAMS = {"J2":{"burst_length":11,"spanning_tree":"random","node_repeats":1},
          "G":{"num_trees":2,"max_attempts":250},
          "J2q21":{"burst_length":2,"spanning_tree":"random","node_repeats":2}}

def load_jsonl(path, legacy):
    with path.open(encoding="utf-8") as stream:
        lines = [(i,json.loads(raw)) for i,raw in enumerate(stream,1)]
    valid = [(i,v) for i,v in lines if not legacy or v["kind"]=="H"]
    result = {v["id"]:(v,f"{path.relative_to(DRONES).as_posix()}:{i}") for i,v in valid}
    assert len(result)==len(valid)
    return result

def source_rows():
    for number, group, expected in ((51,"A",600),(53,"B",525)):
        leg = next(PROJECT.glob(f"Q{number}_*"))/"server_pull/all"
        m = load(Q54/f"static/manifest_q{number}.json")["rows"]
        holders = {r["id"]:r for r in m if not r["ruled_out"]}
        old = load_jsonl(leg/"raw/formal/results.jsonl",True)
        new = load_jsonl(Q54/"server_pull/all/static/raw"/group/"results.jsonl",False)
        assert len({r["id"] for r in m}) == len(m)
        assert len(holders)==expected and holders.keys()==old.keys()==new.keys()
        for i,v in sorted(holders.items()):
            old_record, op = old[i]
            new_record, np_ = new[i]
            assert old_record["group"] == "formal" and new_record["group"] == group
            assert all(v[k]==old_record[k]==new_record[k] for k in KEYS)
            assert v["sha256"] == old_record["instance_sha256"] == new_record["instance_sha256"]
            matrix_file = leg/"inputs/test"/v["path"].split("/")[-1]
            assert v["sha256"] == sha256(matrix_file.read_bytes()).hexdigest()
            with np.load(matrix_file,allow_pickle=False) as npz:
                adj = np.asarray(npz["adjacency"],dtype=bool)
            assert adj.shape == (v["N"],v["N"]) and np.array_equal(adj,adj.T)
            records = {a: (new_record[a],np_) if a in new_record["arm_order"] else
                       (old_record[a],op) for a in ARMS}
            yield v,adj,records

def from_record(r, size, kstar):
    if r is None:
        return dict(legal=False,k=None,target=False,j=None,hbar=None,available_s=None)
    legal, k, j = bool(r["legal"]),r.get("K"),r.get("J")
    hbar = r.get("hbar")
    assert not legal or (isinstance(j,int) and j >= size-k and abs(hbar-j/(size-k)) < 1e-12)
    return dict(legal=legal,k=k,target=legal and k==kstar,j=j,hbar=hbar,available_s=r.get("t"))

def read_cut(v, rec, a, cutoff):
    records = [x for x in rec["readings"] if x["t_read"]==cutoff]
    assert len(records)==1
    raw = records[0] if a==ALGORITHM else records[0]["native"]
    result = from_record(raw,v["N"],v["Kstar"])
    assert result["target"] == bool(raw.get("Kstar_hit"))
    return result

def bfs_partition(v, adj, saved, reading):
    assert saved["t_read"]==30 and bool(saved["legal"])==reading["legal"]
    if not reading["legal"]:
        return False
    unseen = set(range(v["N"]))
    total = 0
    for head,group in saved["clusters"]:
        members = set(group)
        assert len(group)==len(members) and v["L"]<=len(group)<=v["U"]
        assert head in members and members<=unseen
        unseen.difference_update(members)
        left = members-{head}
        queue = deque([(head,0)])
        while queue and left:
            node,distance = queue.popleft()
            reached = {next_node for next_node in left if adj[node,next_node]}
            d = distance+1
            assert not reached or d <= v["H"]
            left.difference_update(reached)
            total += len(reached)*d
            queue.extend((x,d) for x in reached)
        assert not left
    assert not unseen
    assert len(saved["clusters"]) == saved["K"] == reading["k"]
    assert total == saved["J"] == reading["j"]
    return True

def event_read(event,v):
    if event is None:
        return from_record(None,v["N"],v["Kstar"])
    n,k,j = v["N"],event.get("K",v["Kstar"]),event["J"]
    return from_record({"legal":True,"K":k,"J":j,"hbar":j/(n-k),"t":event["t"]},n,v["Kstar"])

def timeline_check(timeline,n,k):
    assert all(x["t"] >= 0 and x["J"] >= n-x.get("K",k) for x in timeline)
    assert all(x["t"]<=y["t"] and x["J"]>=y["J"] for x,y in zip(timeline,timeline[1:]))

def replay(v, timeline, target):
    if not target:
        return None,None,"no_target_legal_at_30s",None
    events = [x for x in timeline if x["t"]<=30]
    assert events
    floor = v["N"]-v["Kstar"]
    by_bound = [x["t"] for x in events if x["J"] == floor]
    without_stall = min(by_bound,default=30.0)
    triggers = [(30.0,3,events[-1],"cap")]
    if by_bound:
        triggers.append((without_stall,0,next(x for x in events if x["J"]==floor),"bound"))
    for x,y in zip(events,(*events[1:],{"t":float("inf")})):
        if x["t"]+7<y["t"]:
            triggers.append((x["t"]+7,1,x,"stall"))
    stop,_,state,reason = min(triggers,key=lambda row: (row[0],row[1]))
    return state,stop,reason,without_stall

def row_pair(v, a, budget, selected, read_a, read_b, ca, cb, without, reason, status):
    b_defined = read_b is not None
    paired = b_defined and read_a["target"] and read_b["target"]
    dj = read_b["j"]-read_a["j"] if paired else None
    dh = (read_b["hbar"]-read_a["hbar"]) if paired else None
    estimate_j = (v["N"]-v["Kstar"])*dh if paired else None
    assert not paired or abs(dj-estimate_j) < 1e-10
    outcome = "win" if paired and dj>0 else "loss" if paired and dj<0 else "tie" if paired else ""
    if not b_defined:
        read_b = dict.fromkeys(read_a)
    acpu,bcpu = selected[ALGORITHM][0]["cpu_s"],selected[a][0]["cpu_s"]
    return {**{q: v[q] if q!="N" else str(v[q]) for q in KEYS},
            "instance_sha256":v["sha256"],"non_heads":v["N"]-v["Kstar"],
            "opponent":a,"budget":budget,"alg1_source":selected[ALGORITHM][1],"opponent_source":selected[a][1],
            "alg1_cutoff_s":ca,"opponent_cutoff_s":cb,"alg1_stop_reason":reason,"diagnostic_status":status,
            "alg1_stop_without_rule_replay_s":without,
            "alg1_30s_run_cpu_s":acpu,"opponent_30s_run_cpu_s":bcpu,
            "alg1_cpu_by_cutoff_s":min(acpu,ca) if ca is not None else None,
            "opponent_cpu_by_cutoff_s":min(bcpu,cb) if cb is not None else None,
            **{"alg1_"+q:w for q,w in read_a.items()},
            **{"opponent_"+q:w for q,w in read_b.items()},
            "common_target_legal":paired,"delta_hbar":dh,"delta_j":dj,"delta_j_from_hbar":estimate_j,
            "alg1_result":outcome}

def collect():
    paired = []
    census = Counter()
    cpu = defaultdict(list)
    for v,adj,selected in source_rows():
        read, timelines = {},{}
        for arm,(record,label) in selected.items():
            r1,r30 = (read_cut(v,record,arm,cutoff) for cutoff in (1.0,30.0))
            cpu[v["N"],arm].append(record["cpu_s"])
            assert isfinite(record["cpu_s"]) and record["cpu_s"]>=0
            if arm!=ALGORITHM:
                assert record["budget"]==30 and record["params"]==PARAMS[arm]
            census["saved_partitions_seen"] += 1
            if bfs_partition(v,adj,record["saved30"],r30):
                census["saved_legal_partitions_BFS"] += 1
            timeline = record["timeline"] if arm==ALGORITHM else record["timeline"]["legal"]
            timeline_check(timeline,v["N"],v["Kstar"])
            census["legal_incumbent_events"] += len(timeline)
            census["legality_flags_changed_between_1s_30s"] += (r1["legal"]!=r30["legal"])
            for reading,cutoff in ((r1,1.0),(r30,30.0)):
                if reading["target"]:
                    candidates = [x for x in timeline
                                  if x["J"]==reading["j"] and x.get("K",v["Kstar"])==reading["k"]
                                  and x["t"]<=cutoff+0.0001]
                    assert candidates, (v["id"],arm,cutoff)
                    if arm==ALGORITHM:
                        reading["available_s"] = min(x["t"] for x in candidates)
                    else:
                        assert reading["available_s"] in {x["t"] for x in candidates}, (v["id"],arm,cutoff)
            timelines[arm] = timeline
            read[arm]=(r1,r30)
        evt, stop, reason, without = replay(v,timelines[ALGORITHM],read[ALGORITHM][1]["target"])
        census["replay_"+reason] += 1
        stalled = event_read(evt,v)
        assert stop is None or stalled["available_s"] <= stop
        for arm in BASELINE:
            for budget,i,t in (("1s",0,1.0),("30s",1,30.0)):
                paired.append(row_pair(v,arm,budget,selected,read[ALGORITHM][i],read[arm][i],t,t,None,"",""))
            paired.append(row_pair(v,arm,"tau7_vs_30s",selected,stalled,read[arm][1],stop,30.0,without,reason,""))
            diag, status = None,"no_alg1_replay_cutoff"
            if stop==30:
                diag,status = read[arm][1],"archived_30s_readout"
            elif stop is not None:
                near = any(abs(x["t"]-stop)<=0.0001+1e-12 for x in timelines[arm])
                if near:
                    status = "incumbent_within_time_resolution"
                else:
                    idx = sum(x["t"]<=stop for x in timelines[arm])
                    diag = event_read(timelines[arm][idx-1] if idx else None,v)
                    status = "archived_timeline"
            census["diagnostic_"+status] += 1
            paired.append(row_pair(v,arm,"tau7_same_cutoff_diagnostic",selected,stalled,diag,
                                   stop,stop,without,reason,status))
    assert len(paired)==13_500 and census["saved_partitions_seen"]==4_500
    return paired,census,cpu

def graph_interval(records,getter):
    groups = defaultdict(list)
    for p in records:
        groups[p["graph"]].append(getter(p))
    graph_ids = sorted(groups)
    n = len(graph_ids)
    if n<2:
        return None,None,n
    block_sizes = np.array([len(groups[k]) for k in graph_ids])
    block_sums = np.array([sum(groups[k]) for k in graph_ids],dtype=float)
    draws = np.random.default_rng(20261028).integers(n,size=(10_000,n))
    simulated = block_sums[draws].sum(axis=1)/block_sizes[draws].sum(axis=1)
    stat = block_sums.sum()/block_sizes.sum()
    if np.ptp(simulated)<1e-14:
        return float(stat),float(stat),n
    leave_out = np.array([(block_sums.sum()-block_sums[i])/(block_sizes.sum()-block_sizes[i]) for i in range(n)])
    residual = leave_out.mean()-leave_out
    energy = residual @ residual
    accel = np.sum(residual**3)/(6*energy**1.5) if energy else 0
    bias = ndtri(np.clip((np.count_nonzero(simulated<stat)+0.5*np.count_nonzero(simulated==stat))/len(draws),
                         .5/len(draws),1-.5/len(draws)))
    nominal = ndtri([.025,.975])
    shifted = nominal+bias
    adjusted = ndtr(bias+shifted/(1-accel*shifted))
    lo,hi = np.quantile(simulated,adjusted)
    return float(lo),float(hi),n

def mean(records,col):
    data = [x[col] for x in records if x[col] is not None]
    return fmean(data) if data else None

def locate_ref(n,a,budget):
    tests = {
        ("G","1s"):("S4",f"N{n} B3E+-G hbar 1s"),
        ("J2q21","30s"):("S4",f"N{n} J2q21 hbar 30s"),
        ("G","tau7_vs_30s"):("S4",f"N{n} G tau7"),
    }
    if n == "500":
        tests |= {("J2","30s"):("S4","N500 J2 hbar 30s"),("G","30s"):("S4","N500 B3E+-G hbar 30s")}
    else:
        tests |= {("J2","30s"):("S1",f"N{n} J2 hbar"),("G","30s"):("S2",f"N{n} G hbar"),
                  ("J2","tau7_vs_30s"):("S3",f"N{n} J2 hbar")}
    return tests.get((a,budget))

def summarize(paired,source,c):
    groups = defaultdict(list)
    for p in paired:
        groups[p["N"],p["opponent"],p["budget"]].append(p)
    assert groups.keys() == set(product(("100","200","400","500"),BASELINE,BUDGETS))
    references = index(source["statements"],("group","test"))
    reports = []
    for (n,a,budget), data in sorted(groups.items()):
        av = [r for r in data if r["opponent_legal"] is not None]
        nn = len(av)
        common = [r for r in av if r["alg1_target"] and r["opponent_target"]]
        full_a = sum(r["alg1_legal"] for r in av)
        full_b = sum(r["opponent_legal"] for r in av)
        target_a = sum(r["alg1_target"] for r in av)
        target_b = sum(r["opponent_target"] for r in av)
        common_n = len(common)
        assert nn>0 and common_n>0
        assert sum(r["common_target_legal"] for r in data)==common_n
        assert len(data)==source["counts"][n]["instances"]
        if budget=="30s":
            c.equal(("Q54_30s_algorithm_count",n,a),target_a,source["counts"][n][ALGORITHM])
            if a in source["counts"][n]:
                c.equal(("Q54_30s_control_count",n,a),target_b,source["counts"][n][a])
        if budget=="tau7_vs_30s":
            stopped = source["stop_times"][n]
            c.equal(("Q54_tau7_count",n,a),target_a,stopped["n"])
            for col, key in (("alg1_cutoff_s","mean"),("alg1_stop_without_rule_replay_s","mean_without_rule")):
                c.equal(("Q54_tau7_"+key,n,a),mean(data,col),stopped[key],1e-12)
            reasons = Counter(r["alg1_stop_reason"] for r in data)
            for reason, ns in stopped["reasons"].items():
                c.equal(("Q54_tau7_reason_"+reason,n,a),reasons[reason],ns)
        h_mean = mean(common,"delta_hbar")
        op_h = mean(common,"opponent_hbar")
        hlo,hhi,graphs = graph_interval(common,lambda r:r["delta_hbar"])
        jlo,jhi,_ = graph_interval(common,lambda r:r["delta_j"])
        llo,lhi,all_graphs = graph_interval(av,lambda r:int(r["alg1_target"])-int(r["opponent_target"]))
        win = sum(r["delta_j"]>0 for r in common)
        loss = sum(r["delta_j"]<0 for r in common)
        ref = references.get(locate_ref(n,a,budget))
        if ref is not None:
            c.equal(("Q54_point_sample_n",n,a,budget),common_n,ref["n"])
            c.equal(("Q54_point_mean",n,a,budget),h_mean,-ref["estimate"],1e-12)
        reports.append(dict(N=n,opponent=a,budget=budget,retained_instances=len(data),available_instances=nn,
                            missing_diagnostic_instances=len(data)-nn,legal_denom=nn,legal_graphs=all_graphs,
                            alg1_full_legal=full_a,opponent_full_legal=full_b,
                            alg1_full_legal_rate=full_a/nn,opponent_full_legal_rate=full_b/nn,
                            alg1_target_legal=target_a,opponent_target_legal=target_b,
                            alg1_target_legal_rate=target_a/nn,opponent_target_legal_rate=target_b/nn,
                            target_legal_rate_diff=(target_a-target_b)/nn,
                            target_legal_rate_diff_lo=llo,target_legal_rate_diff_hi=lhi,
                            only_alg1_target_legal=target_a-common_n,only_opp_target_legal=target_b-common_n,
                            neither_target_legal=nn-target_a-target_b+common_n,
                            common_target_legal=common_n,common_target_legal_graphs=graphs,
                            alg1_win=win,tie=common_n-win-loss,alg1_loss=loss,
                            alg1_mean_hbar=mean(common,"alg1_hbar"),opponent_mean_hbar=op_h,
                            mean_delta_hbar=h_mean,mean_delta_hbar_lo=hlo,mean_delta_hbar_hi=hhi,
                            mean_relative_hbar_saving_pct=100*h_mean/op_h,
                            sum_delta_j=sum(r["delta_j"] for r in common),mean_delta_j=mean(common,"delta_j"),
                            mean_delta_j_lo=jlo,mean_delta_j_hi=jhi,
                            alg1_mean_30s_run_cpu_s=mean(av,"alg1_30s_run_cpu_s"),
                            opponent_mean_30s_run_cpu_s=mean(av,"opponent_30s_run_cpu_s"),
                            alg1_mean_cpu_by_cutoff_s=mean(av,"alg1_cpu_by_cutoff_s"),
                            opponent_mean_cpu_by_cutoff_s=mean(av,"opponent_cpu_by_cutoff_s"),
                            alg1_mean_cpu_by_cutoff_paired_s=mean(common,"alg1_cpu_by_cutoff_s"),
                            opponent_mean_cpu_by_cutoff_paired_s=mean(common,"opponent_cpu_by_cutoff_s"),
                            alg1_mean_incumbent_available_paired_s=mean(common,"alg1_available_s"),
                            opponent_mean_incumbent_available_paired_s=mean(common,"opponent_available_s"),
                            Q54_test=ref["test"] if ref else None,Q54_group=ref["group"] if ref else None,
                            Q54_mean_delta_hbar=-ref["estimate"] if ref else None,
                            Q54_delta_hbar_lo=-ref["hi"] if ref else None,
                            Q54_delta_hbar_hi=-ref["lo"] if ref else None,
                            Q54_alpha=ref.get("level",.05) if ref else None))
    assert sum(r["Q54_test"] is not None for r in reports)==23
    return reports

def main():
    psutil.Process().cpu_affinity([12])
    c = Check()
    pairs,census,cpu = collect()
    c.tables(pairs,rows(STATIC/"static_pairs.csv"),("id","opponent","budget"))
    report = summarize(pairs,load(Q54/"summary/static.json"),c)
    c.tables(report,rows(STATIC/"static_summary.csv"),("N","opponent","budget"))
    write("e4_static_summary.csv",report)
    limits = [{"N":n,"arm":a,"completed_runs":len(values),"CPU_s_min_actual":min(values),
               "CPU_s_max_actual":max(values),"actual_CPU_s_above_30s":sum(x>30 for x in values)}
              for (n,a),values in sorted(cpu.items())]
    write("e4_static_actual_cpu.csv",limits)
    tally = defaultdict(Counter)
    for r in pairs:
        tally[r["N"],r["opponent"],r["budget"]].update([r["diagnostic_status"] or "main"])
    write("e4_static_coverage.csv",
          [{"N":n,"opponent":a,"budget":b,"status":s,"count":count}
           for (n,a,b),stats in sorted(tally.items()) for s,count in sorted(stats.items())])
    c.finish("e4_diff.json", {"instances":len({r["id"] for r in pairs}),"pairs":len(pairs),
                              "summary_rows":len(report),"coverage":census})

if __name__ == "__main__":
    main()

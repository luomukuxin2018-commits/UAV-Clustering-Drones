"""Read-only replay of saved R2 feedback logs. No project code is imported."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parents[1] / "formal"
STARTS = (FORMAL.parent.parent / "代码文件/实验项目/BHCM_v10_实验"
          / "Q64_新测试批_补充对比/server_pull/all/raw/srv_test")
ARMS = ("Vs", "O1s", "O2s", "O3s", "TRrs", "LRc")
HEADS = {"CH", "ISO-CH"}


def partition(pairs):
    return {tuple(group): head for group, head in pairs}


def union(parts):
    return {v for group in parts for v in group}


def owners(parts):
    return {v: head for group, head in parts.items() for v in group}


class Audit:
    def __init__(self, case):
        self.case = case
        self.arm = None
        self.target = None
        self.count = Counter()
        self.issues = Counter()
        self.examples = defaultdict(list)

    def mark(self, name, amount=1):
        self.count[f"{self.arm}/{name}"] += amount

    def check(self, valid, rule, detail=None):
        if not valid:
            item = f"{self.arm}/{rule}"
            self.issues[item] += 1
            if len(self.examples[item]) < 2:
                self.examples[item].append([self.case, self.target, detail])
        return valid


def validate_partition(pairs, scope, audit, label):
    framed = partition(pairs)
    audit.check(len(framed) == len(pairs)
                and sum(map(len, framed)) == len(union(framed))
                and union(framed) <= scope
                and all(group == tuple(sorted(group)) and head in group
                        for group, head in framed.items()),
                label)
    return framed


def mask(group):
    return sum(1 << v for v in group)


class Tick:
    def __init__(self, graph, limits):
        self.graph = graph
        self.low, self.high, self.hops = limits
        self.costs = {}
        self.masks = {}
        self.best = {}

    def edge(self, a, b):
        return bool(self.graph[a] & (1 << b))

    def fits(self, group):
        return self.low <= len(group) <= self.high

    def cost(self, group, head):
        if not self.fits(group) or head not in group:
            return None
        key = group, head
        if key in self.costs:
            return self.costs[key]
        if group not in self.masks:
            self.masks[group] = mask(group)
        unseen = self.masks[group] ^ (1 << head)
        front = 1 << head
        total = 0
        for depth in range(1, self.hops + 1):
            if not unseen or not front:
                break
            next_front = 0
            while front:
                lowest = front & -front
                next_front |= self.graph[lowest.bit_length() - 1]
                front -= lowest
            front = next_front & unseen
            unseen ^= front
            total += depth * front.bit_count()
        self.costs[key] = None if unseen else total
        return self.costs[key]

    def optimal(self, group):
        if group not in self.best:
            self.best[group] = min(((cost, head) for head in group
                                    if (cost := self.cost(group, head)) is not None),
                                   default=(None, None))[1]
        return self.best[group]

    def incumbent(self, group, head):
        if self.cost(group, head) is not None:
            return head
        best = self.optimal(group)
        return head if best is None else best

    def score(self, framed):
        return sum(len(group) for group, head in framed.items() if self.cost(group, head) is not None)


class Archive:
    def __init__(self, trace):
        with np.load(FORMAL / "graphs" / (trace + ".npz"), allow_pickle=False) as source:
            self.packed = source["adjacency"]
            self.keys = source["graph_sha256"].tolist()
            self.n = int(source["n"])
            self.bitorder = str(source["bitorder"])
            self.trace_hash = str(source["trace_sha256"])

    @lru_cache(maxsize=301)
    def rows(self, t):
        n = self.n
        binary = np.unpackbits(self.packed[t], count=n * n, bitorder=self.bitorder).reshape(n, n)
        packed_rows = np.packbits(binary, axis=1, bitorder="little")
        return tuple(int.from_bytes(row, "little") for row in packed_rows)


def changed_components(before, after, missing_old, missing_new):
    old = {(group, True) for group in before} | {((v,), False) for v in missing_old}
    new = {(group, True) for group in after} | {((v,), False) for v in missing_new}
    common = old & new
    left = old - common
    right = new - common
    leftowner = {v: key for key in left for v in key[0]}
    rightowner = {v: key for key in right for v in key[0]}
    while left:
        first = min(left)
        stack = [(first, True)]
        a, b = set(), set()
        while stack:
            item, onleft = stack.pop()
            available, visited, other = (left, a, rightowner) if onleft else (right, b, leftowner)
            if item in available:
                visited.add(item)
                available.remove(item)
                stack.extend((other[v], not onleft) for v in item[0])
        yield min(v for key in a for v in key[0]), a, b


def gate(event, old, new, scope, graph, audit):
    missing_old = scope - union(old)
    missing_new = scope - union(new)
    audit.check(sorted(missing_old) == sorted(event["old_unassigned"]), "gate_old_placeholders")
    audit.check(sorted(missing_new) == sorted(event["candidate_unassigned"]), "gate_new_placeholders")
    scored_old = {g: graph.incumbent(g, h) for g, h in old.items()}
    scored_new = {g: scored_old[g] if g in old else (optimal if (optimal := graph.optimal(g)) is not None else h)
                  for g, h in new.items()}
    audit.check(partition(event["scored_old"]) == scored_old, "gate_incumbent")
    audit.check(partition(event["scored_new"]) == scored_new, "gate_candidate_head")
    result = {g: scored_old[g] for g in old.keys() & new.keys()}
    recorded = {entry["leader"]: entry for entry in event["decisions"]}
    audit.check(len(recorded) == len(event["decisions"]), "gate_duplicate_component")
    seen, accepted = set(), set(result)
    accept_count, reject_count = 0, 0
    for leader, left, right in changed_components(old, new, missing_old, missing_new):
        seen.add(leader)
        before = {g: scored_old[g] for g, real in left if real}
        after = {g: scored_new[g] for g, real in right if real}
        unavailable_old = sorted(g[0] for g, real in left if not real)
        unavailable_new = sorted(g[0] for g, real in right if not real)
        invalid = {g: "head" if graph.fits(g) else "size"
                   for g, h in after.items() if graph.cost(g, h) is None}
        score_old = graph.score(before)
        score_new = graph.score(after)
        accept = not invalid and score_new >= score_old
        if accept:
            accepted.update(after)
            result.update(after)
        else:
            result.update(before)
        accept_count += int(accept)
        reject_count += int(not accept)
        audit.mark("components/accepted" if accept else "components/rejected")
        if invalid:
            audit.mark("components/illegal_new")
        if score_new < score_old:
            audit.mark("components/decreased_score")
        audit.mark("real_singleton_to_placeholder_candidates", sum(
            len(g) == 1 and g[0] in missing_new for g in before))
        audit.mark("placeholder_to_real_singleton_candidates", sum(
            len(g) == 1 and g[0] in missing_old for g in after))
        audit.mark("accepted_real_singleton_to_placeholder", sum(
            accept and len(g) == 1 and g[0] in missing_new for g in before))
        audit.mark("accepted_placeholder_to_real_singleton", sum(
            accept and len(g) == 1 and g[0] in missing_old for g in after))
        rec = recorded.get(leader)
        audit.check(rec is not None and partition(rec["old"]) == before
                    and partition(rec["candidate"]) == after
                    and sorted(rec["old_unassigned"]) == unavailable_old
                    and sorted(rec["candidate_unassigned"]) == unavailable_new
                    and rec["score_old"] == score_old and rec["score_new"] == score_new
                    and rec["accepted"] == accept
                    and rec["coverage_decrease"] == (score_new < score_old)
                    and {tuple(g): why for g, why in rec["invalid"]} == invalid,
                    "gate_component", [leader, score_old, score_new, accept])
    audit.check(seen == recorded.keys(), "gate_component_coverage")
    outcome = "partial" if accept_count and reject_count else (
        "installed" if accept_count else "rejected" if reject_count else "noop")
    audit.check(event["outcome"] == outcome, "gate_outcome")
    audit.check(partition(event["output"]) == result, "gate_output")
    audit.check(graph.score(result) >= graph.score(scored_old), "gate_coverage_non_decrease")
    audit.mark("gate_head_changes", sum(g in old and h != old[g] for g, h in result.items()))
    return result, outcome, accepted


def vm_shape(state, n, hop_limit, audit, label):
    role = state["state"]
    parent = state["parent"]
    hop = state["hop"]
    children = state["children"]
    child_count = state["member"]
    vectors = ("state", "parent", "hop", "children", "member", "next_se",
               "born", "empty_since", "last_heard", "try_connect")
    if not audit.check(all(len(state[field]) == n for field in vectors), label + "_vectors"):
        return {}
    membership = {}
    valid = True
    actual_children = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        s, depth = role[v], hop[v]
        valid &= s in {"SE", "CM", "CH", "ISO-CH"} and 0 <= depth <= hop_limit and -1 <= p < n
        if p >= 0:
            actual_children[p].append(v)
            valid &= s == "CM" and role[p] != "SE" and depth == hop[p] + 1
        if s != "CM":
            valid &= p == -1 and depth == 0
        if s in HEADS:
            membership[v] = [v]
    for v, subtree in enumerate(actual_children):
        valid &= subtree == children[v] and len(subtree) == child_count[v]
    audit.check(valid, label + "_forest")
    if valid:
        for h, group in membership.items():
            for v in group:
                group.extend(actual_children[v])
    return {tuple(sorted(g)): h for h, g in membership.items()}


def inspect_state(arm, state, n, expected, audit, label, at, hop_limit):
    if arm == "O1s":
        actual = {tuple(g): int(h) for h, g in state["cl"].items()}
        off = set(state["pending"])
    elif arm == "O3s":
        groups = {h: [h] for h in state["ch"]}
        members = {int(v): h for v, h in state["cm"].items()}
        valid = set(groups).isdisjoint(members) and set(members.values()) <= groups.keys()
        audit.check(valid, label + "_owners")
        for v, h in members.items():
            if h in groups:
                groups[h].append(v)
        actual = {tuple(sorted(g)): h for h, g in groups.items()}
        off = set(state["off"])
    elif arm == "O2s":
        actual = {tuple(c["members"]): c["head"] for c in state["cl"].values()}
        off = set(state["off"])
        audit.check(all(0 <= int(cid) < state["next_id"] for cid in state["cl"]), label + "_cluster_ids")
        audit.check(all(c["backup"] is None or c["backup"] in set(c["members"]) - {c["head"]}
                        for c in state["cl"].values()), label + "_backup_role")
        non_heads = union(actual) - set(actual.values())
        audit.check(all(int(v) in non_heads and count >= 0
                        for v, count in state["mmiss"].items()), label + "_member_miss_scope")
        audit.check(all(cid in state["cl"] and state["cl"][cid]["backup"] is not None and count >= 0
                        for cid, count in state["hmiss"].items()), label + "_backup_miss_scope")
    elif arm == "LRc":
        actual = {tuple(g): h for cid, g, h in state["cl"]}
        off = None
        ids = [cid for cid, g, h in state["cl"]]
        audit.check(len(set(ids)) == len(ids) and all(0 <= cid < state["next_id"] for cid in ids),
                    label + "_cluster_ids")
    else:
        actual = vm_shape(state, n, hop_limit, audit, label)
        off = None
        observed = state["observed_at"]
        audit.check(1 <= observed <= at
                    and all(1 <= value <= at for field in ("last_heard", "born", "empty_since")
                            for value in state[field])
                    and all(1 <= value <= at + 2 for value in state["next_se"])
                    and all(0 <= a < b < n and 1 <= since <= observed
                            for a, b, since in state["adjacent_since"]), label + "_timers")
    if off is not None:
        audit.check(off == set(range(n)) - union(expected), label + "_unassigned")
    audit.check(actual == expected, label + "_members_heads")
    return actual


def cw_bookkeeping(before, origin, trial, state, output, proposed, launch_obs, audit):
    old_by_head = {c["head"]: (i, c) for i, c in before["cl"].items()}
    original_by_head = {c["head"]: c for c in origin["cl"].values()}
    candidate_by_head = {c["head"]: (i, c) for i, c in trial["cl"].items()}
    old_by_members = {tuple(c["members"]): i for i, c in before["cl"].items()}
    stable_id = True
    correct_backup = True
    members_correct = True
    heads_correct = True
    for cid, c in state["cl"].items():
        g, head, backup = tuple(c["members"]), c["head"], c["backup"]
        if g in old_by_members:
            stable_id &= old_by_members[g] == cid
        use_trial = launch_obs is not None and proposed.get(g) == head
        old = before["cl"].get(cid)
        old_head = old_by_head.get(head, ("", {"members": []}))[1]
        original = original_by_head.get(head, {"members": [], "backup": None})
        candidate_id, native = candidate_by_head.get(head, ("", {"backup": None}))
        if use_trial:
            correct_backup &= backup == native["backup"]
        elif old is not None and old["backup"] in g and old["backup"] != head:
            correct_backup &= backup == old["backup"]
        for v in g:
            if v == head:
                continue
            sv = str(v)
            if use_trial:
                value = trial["mmiss"].get(sv)
            elif v in old_head["members"]:
                value = before["mmiss"].get(sv)
                if launch_obs is not None and v in original["members"]:
                    value = 0 if launch_obs.edge(head, v) else (value or 0) + 1
            else:
                value = 0
            members_correct &= value == state["mmiss"].get(sv)
        value = None
        if backup is not None:
            if use_trial:
                value = trial["hmiss"].get(candidate_id)
            elif old is not None and old["head"] == head and old["backup"] == backup:
                value = before["hmiss"].get(cid)
                if launch_obs is not None and original["backup"] == backup:
                    value = 0 if launch_obs.edge(head, backup) else (value or 0) + 1
        heads_correct &= value == state["hmiss"].get(cid)
    audit.check(stable_id, "cwca_member_stable_ids")
    audit.check(state["next_id"] >= before["next_id"], "cwca_allocator")
    audit.check(correct_backup, "cwca_feedback_backup")
    audit.check(members_correct, "cwca_feedback_member_miss")
    audit.check(heads_correct, "cwca_feedback_backup_miss")


def vm_feedback(before, origin, trial, state, output, old, proposed, accepted,
                launch_obs, current_obs, launch_t, t, audit):
    role, parent, hop = state["state"], state["parent"], state["hop"]
    at_release = launch_obs is not None
    observed_at = launch_t if at_release else before["observed_at"]
    audit.check(state["observed_at"] == observed_at, "vmasc_observation_time")
    valid_branch, valid_reroot = True, True
    clock_errors = []
    for group, head in output.items():
        source = trial if proposed.get(group) == head else before if old.get(group) == head else None
        for v in group:
            p = parent[v]
            if source is None:
                valid_reroot &= p < 0 or current_obs.edge(v, p)
                primary, secondary = (trial, before) if group in accepted else (before, trial)
                target_roles = HEADS if v == head else {"CM"}
                chosen = primary if primary["state"][v] in target_roles or secondary["state"][v] not in target_roles else secondary
                if chosen["state"][v] not in target_roles and v == head:
                    if state["born"][v] != t or state["empty_since"][v] != t:
                        clock_errors.append(["birth", v, state["born"][v], state["empty_since"][v], t])
            else:
                chosen = source
                valid_branch &= (role[v], p, hop[v]) == (source["state"][v], source["parent"][v], source["hop"][v])
            if state["next_se"][v] != chosen["next_se"][v]:
                clock_errors.append(["next_se", v, state["next_se"][v], chosen["next_se"][v]])
            if state["try_connect"][v] != chosen["try_connect"][v]:
                clock_errors.append(["try_connect", v, state["try_connect"][v], chosen["try_connect"][v]])
            heard = chosen["last_heard"][v]
            if p == chosen["parent"][v]:
                if chosen is before and p >= 0 and at_release and origin["parent"][v] == p and launch_obs.edge(v, p):
                    heard = max(heard, launch_t)
            elif p >= 0:
                heard = before["last_heard"][v] if p == before["parent"][v] else t
            if heard != state["last_heard"][v]:
                clock_errors.append(["last_heard", v, p, "live" if chosen is before else "trial", state["last_heard"][v], heard])
            if p >= 0 and not current_obs.edge(v, p):
                audit.mark("vmasc_retained_parent_arc_absent")
        if source is None:
            audit.mark("vmasc_rerooted")
    off = set(range(len(role))) - union(output)
    candidate_off = set(range(len(role))) - union(proposed)
    for v in off:
        source = trial if v in candidate_off else before
        p = source["parent"][v]
        expected_parent = p if (p in off and (p in candidate_off) == (v in candidate_off)
                                and role[p] == "CM") else -1
        valid_branch &= (role[v], parent[v], hop[v]) == (source["state"][v], expected_parent, source["hop"][v])
    audit.check(valid_branch, "vmasc_feedback_retained_forest")
    audit.check(valid_reroot, "vmasc_feedback_reroot_edges")
    audit.check(not clock_errors, "vmasc_feedback_clock", clock_errors[:8])


def state_feedback(arm, before, origin, trial, state, output, old, proposed, accepted,
                   launch_obs, current_obs, launch_t, t, intact, audit):
    if arm == "O2s":
        if launch_obs is not None and intact and proposed == output:
            audit.check(state == trial, "cwca_full_native_copy")
        else:
            cw_bookkeeping(before, origin, trial, state, output, proposed, launch_obs, audit)
    elif arm == "Vs":
        if launch_obs is not None and intact and proposed == output:
            audit.check(state == trial, "vmasc_full_native_copy")
        else:
            vm_feedback(before, origin, trial, state, output, old, proposed, accepted,
                        launch_obs, current_obs, launch_t, t, audit)
    elif arm == "LRc":
        old_ids = {tuple(g): i for i, g, h in before["cl"]}
        audit.check(all(i == old_ids.get(tuple(g), i) for i, g, h in state["cl"]), "lrc_stable_ids")
        audit.check(state["next_id"] >= before["next_id"], "lrc_allocator")


def slots_from_start(groups, heads, scope):
    active = {i: (tuple(sorted(g)), h, False, False)
              for i, (g, h) in enumerate(zip(groups, heads, strict=True))}
    for v in sorted(scope - union(g for g, h, a, s in active.values())):
        active[len(active)] = ((v,), v, True, False)
    return active


def slots(log):
    return {cid: (tuple(g), h, off, straggler) for cid, g, h, off, straggler in log}


def real(struct):
    return {g: head for g, head, off, straggler in struct.values() if not off}


def graph_id(event, key, archive, t, audit, rule):
    audit.check(event.get(key) == archive.keys[t], rule)


def observed_calls(data, audit):
    calls = {e["id"]: e for e in data["calls"]}
    launches = defaultdict(list)
    installs = defaultdict(list)
    cancel = defaultdict(list)
    refresh = defaultdict(list)
    for event in data["launches"]:
        launches[event["t"]].append(event)
    for event in data["installs"]:
        installs[event["t"]].append(event)
    for event in data["head_refresh"]:
        refresh[event["t"]].append(event)
    for call in calls.values():
        if call["outcome"] == "cancelled":
            cancel[call["cancelled_at"]].append(call["id"])
    audit.check(len(calls) == len(data["calls"]) == len(data["launches"])
                and set(calls) == {e["task"] for e in data["launches"]}, "call_launch_bijection")
    expected = {c["id"] for c in calls.values() if c["outcome"] in {"noop", "installed", "partial", "rejected"}}
    audit.check(expected == {e["task"] for e in data["installs"]}
                and len(expected) == len(data["installs"]), "call_install_bijection")
    for k in ("wall", "cpu"):
        measured = data["timings"][f"solver_{k}_s"]
        audit.check(math.isclose(measured, math.fsum(c[f"{k}_s"] for c in calls.values()),
                                 rel_tol=1e-12, abs_tol=1e-12), f"timing_sum_{k}")
    audit.check(Counter(c["outcome"] for c in calls.values()) == data["scores"]["call_outcomes"],
                "call_outcomes_aggregate")
    return calls, launches, installs, cancel, refresh


def launch_time(call, event, archive, limit, audit):
    t = event["t"]
    delay = max(1, math.ceil(call["wall_s"]))
    release = call["t_release"]
    wrap = call["outcome"]
    audit.mark("calls/" + wrap)
    audit.mark("calls_by_kind/" + call["kind"] + "/" + wrap)
    if delay > 1:
        audit.mark("delay_gt_one")
    if call["queue_wait"]:
        audit.mark("wait_gt_zero")
    if release == limit:
        audit.mark("due_last_tick")
    if call.get("resolved_at") == limit:
        audit.mark("resolved_last_tick")
    audit.check(1 <= t < limit and t == call["t_launch"] and call["kind"] == event["kind"],
                "launch_time_and_kind")
    audit.check(call["wall_s"] >= 0 and call["cpu_s"] >= 0 and delay == call["delay"]
                and call["queue_wait"] >= 0 and release == t + delay + call["queue_wait"], "clock_release")
    if audit.arm != "TRrs" or call["kind"] == "split":
        audit.check(call["v_s"] == call["wall_s"], "clock_native_wall")
    if wrap == "cancelled":
        audit.check(t <= call["cancelled_at"] < release and call["resolved_at"] is None
                    and call.get("release_graph_sha256") is None, "cancel_time")
    elif wrap == "censored":
        audit.check(release > limit and call["resolved_at"] is None and call["cancelled_at"] is None
                    and call.get("release_graph_sha256") is None, "censored_time")
    else:
        audit.check(release <= limit and call["resolved_at"] == release and call["cancelled_at"] is None,
                    "settlement_time")
        graph_id(call, "release_graph_sha256", archive, release, audit, "call_release_graph")
    graph_id(event, "graph_sha256", archive, t, audit, "launch_graph")
    graph_id(call, "launch_graph_sha256", archive, t, audit, "call_launch_graph")
    return release


def regional_finish(active, scope_ids, returned, output, scope, call, next_id, audit):
    stated = slots(returned)
    audit.check(len(stated) == len(returned) and real(stated) == output
                and union(g for g, h, off, s in stated.values()) == scope
                and sum(len(g) for g, h, off, s in stated.values()) == len(scope),
                "regional_feedback_partition")
    output_scope = output | {(v,): v for v in scope - union(output)}
    old_groups = {active[cid][0]: cid for cid in scope_ids}
    expected = {}
    for g, h in sorted(output_scope.items()):
        off = g not in output
        previous = old_groups.get(g)
        if previous is not None and active[previous][2] == off:
            ident = previous
            straggler = active[previous][3]
        else:
            ident = next_id
            next_id += 1
            straggler = call["kind"] == "split" and len(g) == 1 and not off
        expected[ident] = (g, h, off, straggler)
    audit.check(stated == expected, "regional_feedback_identity_role")
    for cid in scope_ids:
        del active[cid]
    active.update(expected)
    return next_id


def run_arm(data, arm, case, start, archive, graph_ticks, audit):
    audit.arm = arm
    n = case["N"]
    scope = set(range(n))
    limit = case["limit"]
    current = validate_partition(data["initial"], scope, audit, "initial_partition")
    audit.check(current == partition(zip(start["groups"], start["heads"], strict=True)), "initial_roster")
    audit.check(len(data["frames"]) == len(data["served"]) == limit == data["limit"], "horizon")
    calls, launch_at, installs_at, cancel_at, refresh_at = observed_calls(data, audit)
    regional = arm == "TRrs"
    if regional:
        active = slots_from_start(start["groups"], start["heads"], scope)
        next_id = len(active)
        busy_until = 0
    pending = {}
    previous_state = None
    live_changed = False
    serial_id = 0
    for t, frame in enumerate(data["frames"], 1):
        obs = graph_ticks[t]
        expected_refresh = []
        audit.target = t
        due = {ident for ident, job in pending.items() if job[0] == t}
        expected_install = {ident for ident in due if calls[ident]["outcome"] != "failed"}
        audit.check(expected_install == {event["task"] for event in installs_at[t]}, "due_call_selection")
        for event in installs_at[t]:
            ident = event["task"]
            audit.target = [t, ident]
            if not audit.check(ident in due, "event_has_due_task"):
                continue
            _, launch, ids = pending[ident]
            call = calls[ident]
            graph_id(event, "graph_sha256", archive, t, audit, "settlement_graph")
            audit.check(t == call["t_release"] == call["resolved_at"] and event["kind"] == call["kind"]
                        and event["launch"] == call["t_launch"], "settlement_trace")
            if regional:
                old_struct = {cid: active[cid] for cid in ids}
                old = real(old_struct)
                local_scope = union(g for g, h, off, s in old_struct.values())
                free = set(call["free"])
                full = validate_partition(call["proposal"], local_scope, audit, "regional_proposal_partition")
                new = {g: h for g, h in full.items() if len(g) != 1 or g[0] not in free}
                audit.check(union(full) == local_scope and free <= {g[0] for g in full if len(g) == 1}
                            and new == partition(call["proposal_real"]), "regional_proposal_roles")
            else:
                old = current
                local_scope = scope
                new = partition(call["proposal"])
            audit.check(partition(event["old"]) == old, "settlement_live_roster_and_head")
            audit.check(partition(event["candidate"]) == new, "settlement_original_proposal")
            output, outcome, accepted = gate(event, old, new, local_scope, obs, audit)
            audit.check(call["outcome"] == outcome, "call_gate_outcome")
            if regional:
                next_id = regional_finish(active, ids, event["state_after"], output,
                                          local_scope, call, next_id, audit)
            else:
                committed_state = event["state_after"]
                inspect_state(arm, committed_state, n, output, audit, "committed_state", t, obs.hops)
                if arm != "LRc":
                    audit.check({tuple(g): int(h) for h, g in event["feedback"].items()} == output,
                                "feedback_mapping")
                state_feedback(arm, previous_state, launch["state"], call["state_proposed"], committed_state,
                               output, old, new, accepted, graph_ticks[launch["t"]], obs,
                               launch["t"], t, not live_changed, audit)
                previous_state = committed_state
                current = output
        for ident in due:
            if calls[ident]["outcome"] == "failed":
                audit.check(regional and not calls[ident].get("proposal_returned")
                            and calls[ident].get("proposal") is None, "failed_proposal_absent")
            pending.pop(ident)
        audit.target = t
        if regional:
            for cid, (g, head, off, straggler) in active.items():
                next_head = obs.incumbent(g, head)
                if next_head != head:
                    expected_refresh.append((cid, g, head, next_head))
                    active[cid] = (g, next_head, off, straggler)
            current = real(active)
            read_refresh = [(cid, tuple(g), a, b) for e in refresh_at[t] for cid, g, a, b in e["changes"]]
            audit.check(sorted(expected_refresh) == sorted(read_refresh), "regional_incumbent_refresh")
            audit.mark("extra_head_refreshes", len(expected_refresh))
            for refresh in refresh_at[t]:
                graph_id(refresh, "graph_sha256", archive, t, audit, "refresh_graph")
        else:
            refreshed = {g: obs.incumbent(g, h) for g, h in current.items()}
            changed = refreshed != current
            audit.check(len(refresh_at[t]) == int(changed), "incumbent_refresh_record")
            if changed:
                audit.mark("extra_head_refreshes", sum(refreshed[g] != h for g, h in current.items()))
                if refresh_at[t]:
                    refresh = refresh_at[t][0]
                    graph_id(refresh, "graph_sha256", archive, t, audit, "refresh_graph")
                    audit.check(partition(refresh["old"]) == current
                                and partition(refresh["output"]) == refreshed, "incumbent_refresh_contents")
                    state = refresh["state_after"]
                    inspect_state(arm, state, n, refreshed, audit, "refreshed_state", t, obs.hops)
                    if previous_state is not None:
                        state_feedback(arm, previous_state, previous_state, previous_state, state, refreshed,
                                       current, current, set(), None, obs, None, t, False, audit)
                    previous_state = state
                current = refreshed
                live_changed = True
        audit.check(partition(frame) == current, "effective_tick_members_and_heads")
        audit.check(obs.score(current) == data["served"][t - 1], "effective_tick_compliance")
        audit.mark("frames")
        if not regional:
            audit.check(len(launch_at[t]) == int(t < limit and not pending), "single_slot_occupancy")
        locked_before_cancellation = set(pending)
        if cancel_at[t]:
            audit.check(regional and all(ident in pending for ident in cancel_at[t])
                        and any(e["kind"] == "rebuild" for e in launch_at[t]), "rebuild_explains_cancellation")
            for ident in cancel_at[t]:
                pending.pop(ident, None)
            audit.check(not pending, "rebuild_cancels_all_pending")
        for launch in launch_at[t]:
            ident = launch["task"]
            audit.target = [t, ident]
            call = calls[ident]
            release = launch_time(call, launch, archive, limit, audit)
            if regional:
                recorded = slots(launch["state"])
                ids = set(recorded)
                audit.check(len(ids) == len(launch["state"]) and ids <= active.keys()
                            and all(active[cid] == value for cid, value in recorded.items()),
                            "regional_launch_live_ident_members_heads_roles")
                if "region_ids" in call:
                    audit.check(sorted(ids) == call["region_ids"]
                                and len(ids) == call["region_clusters"]
                                and sum(len(g) for g, h, off, s in recorded.values()) == call["region_nodes"]
                                and sum(off for g, h, off, s in recorded.values()) == call["n_placeholders"],
                                "regional_launch_scope")
                if call["kind"] == "rebuild":
                    audit.check(not pending and ids == active.keys()
                                and locked_before_cancellation == set(cancel_at[t]), "rebuild_lock_and_scope")
                    busy_until = t
                locked_ids = {cid for _, __, job_ids in pending.values() for cid in job_ids}
                audit.check(not ids.intersection(locked_ids), "regional_launch_exclusive_lock")
                expected_wait = 0 if call["kind"] == "split" else max(0, busy_until - t)
                audit.check(call["queue_wait"] == expected_wait, "regional_sequential_queue")
                if call["kind"] != "split":
                    busy_until = release
            else:
                ids = None
                audit.check(ident == f"q{serial_id}" and not pending, "single_slot_fifo")
                audit.check(call["queue_wait"] == 0 and call["outcome"] != "cancelled", "single_slot_no_external_wait")
                serial_id += 1
                audit.check(partition(launch["frame"]) == current, "launch_live_roster_and_head")
                if previous_state is None:
                    inspect_state(arm, launch["state"], n, current, audit, "launch_state", t, obs.hops)
                else:
                    audit.check(previous_state == launch["state"], "launch_state_is_last_committed")
                previous_state = launch["state"]
                proposal = validate_partition(call["proposal"], scope, audit, "proposal_partition")
                inspect_state(arm, call["state_proposed"], n, proposal, audit, "proposed_state", t, obs.hops)
                if arm == "Vs":
                    audit.check(call["state_proposed"]["observed_at"] == t, "vmasc_native_launch_observation")
                live_changed = False
            pending[ident] = (release, launch, ids)
        audit.target = t
    audit.check(set(pending) == {ident for ident, c in calls.items() if c["outcome"] == "censored"},
                "final_pending_equals_censored")
    audit.mark("files")


def audit_trace(task):
    trace, cases, arms, cpus = task
    worker = int(os.getpid())
    process = psutil.Process(worker)
    # ProcessPoolExecutor IDs are distinct and stable across submitted traces.
    from multiprocessing import current_process
    slot = (current_process()._identity or (1,))[-1] - 1
    if cpus:
        process.cpu_affinity([cpus[slot % len(cpus)]])
    archive = Archive(trace)
    results = []
    for case in cases:
        audit = Audit(case["unit"])
        audit.arm = "archive"
        audit.check(archive.n == case["N"] and archive.trace_hash == case["trace_sha256"]
                    and len(archive.keys) == case["limit"] + 1, "graph_metadata")
        start_file = STARTS / case["unit"] / "start_GL/partition.json"
        start_bytes = start_file.read_bytes()
        audit.check(hashlib.sha256(start_bytes).hexdigest() == case["start_sha256"], "original_gl_hash")
        start = json.loads(start_bytes)
        graph_ticks = [None] + [Tick(archive.rows(t), case["constraint"])
                                for t in range(1, case["limit"] + 1)]
        folder = FORMAL / "raw" / case["unit"]
        for arm in arms:
            data = json.loads(gzip.decompress((folder / (arm + ".json.gz")).read_bytes()))
            audit.arm = arm
            audit.check(data["arm"] == arm and data["case"] == case, "file_identity")
            try:
                run_arm(data, arm, case, start, archive, graph_ticks, audit)
            except Exception as exc:
                audit.check(False, "exception", [type(exc).__name__, str(exc)])
                import traceback
                audit.examples[f"{arm}/exception"].append(traceback.format_exc())
        results.append((case["unit"], audit.count, audit.issues, dict(audit.examples)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--cpus", type=int, nargs="*", default=[8, 9, 10, 11])
    parser.add_argument("--case", action="append", help="Restrict to these exact case IDs.")
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--output", required=True, help="Filename in the audit directory.")
    args = parser.parse_args()
    target = HERE / args.output
    if target.parent.resolve() != HERE:
        parser.error("Use one filename directly under audit/feedback")
    design = json.loads((FORMAL / "design.json").read_bytes())
    groups = defaultdict(list)
    for entry in design:
        if args.case is None or entry["unit"] in args.case:
            groups[entry["trace"]].append(entry)
    if not groups or args.case is not None and sum(map(len, groups.values())) != len(set(args.case)):
        parser.error("Selected case IDs must occur in formal/design.json")
    tasks = [(trace, cases, args.arm or ARMS, args.cpus) for trace, cases in groups.items()]
    started = perf_counter()
    counts, issues = Counter(), Counter()
    examples = defaultdict(list)
    discrepant_cases = defaultdict(list)
    per_case = {}
    cases_complete = 0
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        batches = executor.map(audit_trace, tasks, chunksize=1) if executor else map(audit_trace, tasks)
        for done, batch in enumerate(batches, 1):
            for case, case_counts, case_issues, case_examples in batch:
                cases_complete += 1
                counts.update(case_counts)
                issues.update(case_issues)
                for key, samples in case_examples.items():
                    examples[key].extend(samples[:max(0, 6 - len(examples[key]))])
                for key in case_issues:
                    discrepant_cases[key].append(case)
                per_case[case] = {"counts": case_counts, "issues": case_issues}
            if done == len(tasks) or done % 10 == 0 or done == 1:
                print(f"traces {done}/{len(tasks)} cases {cases_complete} rule hits {sum(issues.values())} "
                      f"seconds {perf_counter()-started:.1f}", flush=True)
    finally:
        if executor:
            executor.shutdown()
    report = {"files": cases_complete * len(args.arm or ARMS), "cases": cases_complete,
              "traces": len(tasks), "seconds": perf_counter() - started,
              "counts": counts, "issues": issues, "examples": examples,
              "discrepant_cases": discrepant_cases, "by_case": per_case}
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"wrote {target.name}", flush=True)
    for key, count in issues.most_common():
        print(f"{key}: {count}, cases {len(discrepant_cases[key])}, first {examples[key][0]}", flush=True)
    raise SystemExit(bool(issues))


if __name__ == "__main__":
    main()





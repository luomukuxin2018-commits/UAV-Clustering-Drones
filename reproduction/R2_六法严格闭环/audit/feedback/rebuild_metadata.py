"""Cross-reference the archived auxiliary TRrs rebuild markers with actual decisions."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parents[1] / "formal"
OUTCOMES = ("installed", "partial", "rejected", "noop", "failed", "cancelled", "censored")


def read(path):
    return json.loads(path.read_bytes())


def csv_save(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_sets(frame):
    return {tuple(g) for g, h in frame}


def summarize(case):
    unit = case["unit"]
    case_path = FORMAL / "raw" / unit
    raw = json.loads(gzip.decompress((case_path / "TRrs.json.gz").read_bytes()))
    complete = read(case_path / "complete.json")
    summary = raw["native_controller"]["rebuilds"]
    rb_log = {record["t_launch"]: record for record in raw["native_controller"]["rb_log"]}
    calls = [call for call in raw["calls"] if call["kind"] == "rebuild"]
    by_task = {e["task"]: e for e in raw["installs"]}
    assert len(rb_log) == len(calls) == summary["launched"]
    assert raw["scores"]["call_outcomes"] == complete["arms"]["TRrs"]["scores"]["call_outcomes"]
    assert raw["timings"]["solver_wall_s"] == complete["arms"]["TRrs"]["timings"]["solver_wall_s"]
    assert Counter(c["outcome"] for c in raw["calls"]) == raw["scores"]["call_outcomes"]
    assert raw["scores"]["served_uav_ticks"] == sum(raw["served"])
    role_counts = Counter()
    for event in raw["installs"]:
        before = {v for g, h in event["old"] for v in g}
        after = {v for g, h in event["output"] for v in g}
        role_counts[f"{event['kind']}/unassigned_to_real"] += len(after - before)
        role_counts[f"{event['kind']}/real_to_unassigned"] += len(before - after)
        role_counts[f"{event['kind']}/new_real_singletons_proposed"] += len(
            {g[0] for g, h in event["candidate"] if len(g) == 1}
            - {g[0] for g, h in event["old"] if len(g) == 1})
        role_counts[f"{event['kind']}/new_real_singletons_applied"] += len(
            {g[0] for g, h in event["output"] if len(g) == 1}
            - {g[0] for g, h in event["old"] if len(g) == 1})
    counts = Counter()
    task_rows = []
    for call in calls:
        outcome = call["outcome"]
        launched = call["t_launch"]
        settled = call["resolved_at"]
        legacy = rb_log[launched]
        counts[outcome] += 1
        counts["settled"] += int(settled is not None)
        counts["legacy_t_install_nonblank"] += int(legacy["t_install"] is not None)
        counts["false_positive_installed"] += int(legacy["t_install"] is not None
                                                  and outcome not in ("installed", "partial"))
        event = by_task.get(call["id"])
        membership_change = None
        gate_head_change = None
        if event is not None:
            assert settled == call["t_release"] == event["t"]
            assert outcome == event["outcome"]
            previous_tick = raw["frames"][settled - 2]
            effective = raw["frames"][settled - 1]
            assert event["old"] == previous_tick and event["output"] == effective
            membership_change = group_sets(effective) != group_sets(previous_tick)
            old_heads, new_heads = dict((tuple(g), h) for g, h in previous_tick), dict((tuple(g), h) for g, h in effective)
            gate_head_change = sum(old_heads[g] != new_heads[g] for g in old_heads.keys() & new_heads)
            assert membership_change == (outcome in ("installed", "partial"))
            counts["actual_membership_change"] += int(membership_change)
            counts["same_member_head_changes"] += gate_head_change
        else:
            assert outcome in ("failed", "cancelled", "censored")
        assert legacy["t_install"] == settled
        task_rows.append(dict(unit=unit, motion=case["motion"], N=case["N"], task=call["id"],
                              launched_tick=launched, wall_s=call["wall_s"], delay_ticks=call["delay"],
                              scheduled_release_tick=call["t_release"], legacy_t_install=legacy["t_install"],
                              legacy_next_trigger=legacy["next_trigger"], resolved_tick=settled,
                              accepted_tick=settled if outcome in ("installed", "partial") else None,
                              outcome=outcome, cancelled_at=call["cancelled_at"],
                              gate_components=len(event["decisions"]) if event is not None else None,
                              accepted_components=sum(d["accepted"] for d in event["decisions"]) if event is not None else None,
                              rejected_components=sum(not d["accepted"] for d in event["decisions"]) if event is not None else None,
                              actual_frame_membership_change=membership_change,
                              same_members_head_changes=gate_head_change))
    assert summary["installed"] == counts["settled"] == counts["legacy_t_install_nonblank"]
    assert summary["censored"] == summary["launched"] - counts["settled"]
    mismatches = counts["false_positive_installed"]
    spans = Counter(f"{call['kind']}/{call['outcome']}" for call in raw["calls"])
    counts["launched"] = len(calls)
    counts["legacy_reported_installed"] = summary["installed"]
    counts["legacy_reported_censored"] = summary["censored"]
    cases_with_mismatch = int(mismatches > 0)
    case_row = dict(unit=unit, motion=case["motion"], N=case["N"],
                    legacy_launched=summary["launched"],
                    legacy_installed=summary["installed"],
                    legacy_censored=summary["censored"],
                    correctly_settled=counts["settled"],
                    **{key: counts[key] for key in OUTCOMES},
                    actual_applied=counts["installed"] + counts["partial"],
                    actual_membership_change=counts["actual_membership_change"],
                    same_members_head_changes=counts["same_member_head_changes"],
                    legacy_false_positive_installed=mismatches)
    return case_row, task_rows, counts, spans, role_counts, cases_with_mismatch


def main():
    results = [summarize(case) for case in read(FORMAL / "design.json")]
    case_rows, call_rows, sums, full_call_counts, roles, cases_with_mismatch = zip(*results, strict=True)
    csv_save("tr_rebuild_metadata_cases.csv", case_rows)
    csv_save("tr_rebuild_metadata_tasks.csv", [task for case in call_rows for task in case])
    total = Counter()
    call_total = Counter()
    role_total = Counter()
    for values in roles:
        role_total.update(values)
    for count, calls in zip(sums, full_call_counts, strict=True):
        total.update(count)
        call_total.update(calls)
    output = dict(cases=len(case_rows), cases_with_legacy_overcount=sum(cases_with_mismatch),
                  rebuilds={key: total[key] for key in ("launched", *OUTCOMES, "settled",
                            "actual_membership_change", "same_member_head_changes",
                            "legacy_reported_installed", "legacy_reported_censored", "false_positive_installed")},
                  all_tr_kind_outcomes=call_total, all_tr_node_role_transitions=role_total)
    text = json.dumps(output, indent=2, ensure_ascii=False)
    (HERE / "tr_rebuild_metadata_summary.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()



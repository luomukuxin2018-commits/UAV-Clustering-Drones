"""Pair by trajectory and resample within scale, never within ticks."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, LIMIT, OUT, np, read, table, write

POLICIES = ('native', 'direct', 'components', 'whole')


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None)


def longest(events):
    return max((sum(1 for _ in block) for yes, block in itertools.groupby(events) if yes),
               default=0)


def pct(n, served):
    assert len(served) == LIMIT and min(served) >= 0 and max(served) <= n
    return 100 * sum(served) / (n * LIMIT)


def interval(rows, field, seed=62021):
    rng = np.random.default_rng(seed)
    strata = [np.array([r[field] for r in rows if r['N'] == n])
              for n in sorted({r['N'] for r in rows})]
    draws = np.stack([v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
                      for v in strata])
    lo, hi = np.quantile(draws.mean(axis=0), [.025, .975])
    return dict(unit_count=len(rows), mean=np.mean([v.mean() for v in strata]),
                lo=lo, hi=hi, neg=sum(r[field] < -1e-10 for r in rows),
                tie=sum(abs(r[field]) <= 1e-10 for r in rows),
                pos=sum(r[field] > 1e-10 for r in rows),
                minimum=min(r[field] for r in rows), maximum=max(r[field] for r in rows))


def selections(rows, field):
    for motion in ('M1', 'M2'):
        selected = [x for x in rows if x['motion'] == motion]
        yield motion, 'all', interval(selected, field)
        for unit in (100, 200, 400):
            yield motion, str(unit), interval([x for x in selected if x['N'] == unit], field)


def score_fair(case):
    path = OUT / 'raw' / case['unit'] / 'fairness.json.gz'
    j = read(path)
    assert j['N'] == case['N'] and j['block'] == case['block']
    n = case['N']
    meta = {k: case[k] for k in ('unit', 'motion', 'N', 'block', 'family')}
    frozen = pct(n, j['references']['frozen']['served'])
    rehead = pct(n, j['references']['heads_only']['served'])
    all_rows = []
    for arm in ARMS:
        a = j['arms'][arm]
        for policy in POLICIES:
            q = a[policy]
            vs_tr = j['arms']['TRrs'][policy]
            events = q['events']
            scores = q['served']
            no_heads = [tuple(tuple(g) for g, h in frame) for frame in q['frames']]
            members = sum(g != h for g, h in itertools.pairwise(no_heads))
            same_as_frozen = no_heads[0] == no_heads[-1] and members == 0
            direct_frames = a['direct']['frames']
            direct_members = [tuple(tuple(g) for g, h in frame) for frame in direct_frames]
            changed = [bool(x) for x in events]
            rejected = [any(not e[3] for e in x) for x in events]
            all_rejected = [bool(x) and all(not e[3] for e in x) for x in events]
            all_rows.append(dict(**meta, arm=arm, policy=policy, A=pct(n, scores),
                frozen_A=frozen, heads_only_A=rehead,
                gain_vs_frozen=pct(n, scores)-frozen, gain_vs_heads_only=pct(n, scores)-rehead,
                TRrs_minus_arm=pct(n, vs_tr['served'])-pct(n, scores),
                gain_vs_direct=pct(n, scores)-pct(n, a['direct']['served']),
                member_change_ticks=members, no_member_update=int(same_as_frozen),
                head_or_member_change_ticks=sum(g != h for g, h in itertools.pairwise(q['frames'])),
                disagreement_ticks=sum(g != h for g, h in zip(direct_frames, q['frames'], strict=True)),
                member_disagreement_ticks=sum(g != h for g, h in zip(
                    direct_members, no_heads, strict=True)),
                changed_candidates=sum(changed), rejection_ticks=sum(rejected),
                wholly_rejected_ticks=sum(all_rejected), max_reject_streak=longest(rejected),
                max_wholly_rejected_streak=longest(all_rejected),
                accepted_blocks=sum(e[3] for es in events for e in es),
                rejected_blocks=sum(not e[3] for es in events for e in es)))
    return all_rows


def fairness(items):
    rows = [o for case in items for o in score_fair(case)]
    assert len(rows) == 60 * 6 * 4
    table(OUT / 'fairness_units.csv', rows)
    summary = []
    for arm, policy in itertools.product(ARMS, POLICIES):
        sel = [x for x in rows if x['arm'] == arm and x['policy'] == policy]
        for motion in ('M1', 'M2'):
            sub = [x for x in sel if x['motion'] == motion]
            assert len(sub) == 30
            summary.append(dict(arm=arm, policy=policy, motion=motion,
                **{k: np.mean([x[k] for x in sub]) for k in (
                    'A', 'frozen_A', 'heads_only_A', 'member_change_ticks', 'disagreement_ticks',
                    'member_disagreement_ticks',
                    'rejection_ticks', 'wholly_rejected_ticks', 'accepted_blocks', 'rejected_blocks')},
                full_no_members=sum(x['no_member_update'] for x in sub),
                max_reject_streak=max(x['max_reject_streak'] for x in sub),
                max_wholly_rejected_streak=max(x['max_wholly_rejected_streak'] for x in sub)))
    table(OUT / 'fairness_summary.csv', summary)
    paired = []
    for arm, policy in itertools.product(ARMS, POLICIES):
        sel = [x for x in rows if x['arm'] == arm and x['policy'] == policy]
        for field in ('TRrs_minus_arm', 'gain_vs_frozen', 'gain_vs_heads_only', 'gain_vs_direct'):
            for motion, n, q in selections(sel, field):
                paired.append(dict(arm=arm, policy=policy, motion=motion, stratum=n,
                                   block='all', contrast=field, **q))
            for motion, block in itertools.product(('M1', 'M2'), (0, 1)):
                sub = [x for x in sel if x['motion'] == motion and x['block'] == block]
                paired.append(dict(arm=arm, policy=policy, motion=motion, stratum='all',
                                   block=block, contrast=field, **interval(sub, field)))
    table(OUT / 'fairness_pairs.csv', paired)


def clock_eff(case):
    u, n = case['unit'], case['N']
    path = OUT / 'raw' / u
    meta = read(path / 'timing_meta.json')
    ref, null, cf, a1, a2, b1, b2 = (read(path / f'{label}.json.gz') for label in
        ('A0', 'A0_replay', 'B0_replay', 'A1', 'A2', 'B1', 'B2'))
    assert null['frames'] == ref['frames'] and null['served'] == ref['served']
    for a, b in zip(null['events'], ref['events'], strict=True):
        assert a == dict(b, source_reused=True)
    old = {e['task']: e for e in ref['events']}
    common = [e for e in cf['events'] if e['task'] in old]
    assert all(e['seconds'] == old[e['task']]['seconds']
               and e['proposal'] == old[e['task']]['proposal']
               and e['source_reused'] for e in common)
    assert sum(e['source_reused'] for e in cf['events']) == len(common)
    shifted = [e for e in cf['events'] if e['delay'] != e['base_delay']]
    first_shift = min((e['t'] for e in shifted), default=None)
    first_common_release_change = min((min(e['release'], old[e['task']]['release'])
        for e in common if e['release'] != old[e['task']]['release']), default=None)
    f_state = first_diff(ref['frames'], cf['frames'])
    f_score = first_diff(ref['served'], cf['served'])
    f_task = next((min(a['t'], b['t']) for a, b in zip(ref['events'], cf['events'])
                   if a['task'] != b['task']), None)
    if f_task is None and len(ref['events']) != len(cf['events']):
        f_task = (ref if len(ref['events']) > len(cf['events']) else cf)['events'][
            min(len(ref['events']), len(cf['events']))]['t']
    if first_shift is None:
        assert f_score is None and f_state is None and f_task is None
    else:
        assert all(i is None or i >= first_shift for i in (f_state, f_score, f_task))
    if f_state is not None:
        assert first_common_release_change is not None and f_state >= first_common_release_change
    if f_score is not None:
        assert first_common_release_change is not None and f_score >= first_common_release_change
    tape = meta['tape']
    planned_reservation = 0.0
    overlap_before_cancel = 0.0
    occupied_ticks = set()
    for event in cf['events']:
        start, release = event['start'], event['release']
        cancel = event['cancelled']
        end = min(release, cancel) if cancel is not None else release
        planned = sum(tape[start - 1:release - 1])
        assert np.isclose(event['controller_s'], planned, atol=1e-9)
        live = range(start, min(end, len(tape) + 1))
        assert occupied_ticks.isdisjoint(live)
        occupied_ticks.update(live)
        planned_reservation += planned
        overlap_before_cancel += sum(tape[t - 1] for t in live)
    ar, br, ax, ay, bx, by = [pct(n, a['served']) for a in (ref, cf, a1, a2, b1, b2)]
    trace = dict(**{k:case[k] for k in ('unit','motion','N','family')},
        cpu=meta['cpu'], order='-'.join(meta['order']), A0=ar, B0=br,
        A1=ax, A2=ay, B1=bx, B2=by,
        replay_difference=br-ar, wall_difference=(bx+by-ax-ay)/2,
        AA_signed=ay-ax, BB_signed=by-bx, AA_abs=abs(ay-ax), BB_abs=abs(by-bx),
        replay_tasks_A=len(old), replay_tasks_B=len(cf['events']),
        common_solver_tasks=len(common), replay_shifted_calls=len(shifted),
        first_shift=first_shift, first_common_release_change=first_common_release_change,
        first_deployment_divergence=f_state,
        first_served_divergence=f_score, first_task_divergence=f_task,
        wall_AA_first_served=first_diff(a1['served'], a2['served']),
        wall_BB_first_served=first_diff(b1['served'], b2['served']),
        controller_reserved_s=sum(tape), planned_controller_reservation_s=planned_reservation,
        controller_overlap_before_cancel_s=overlap_before_cancel,
        cancelled_calls=sum(e['cancelled'] is not None for e in cf['events']))
    wall = []
    runs = dict(A0=ref, A1=a1, A2=a2, B1=b1, B2=b2)
    for mode, a in runs.items():
        segments = a['segments']
        solver = sum(e['wall_s'] for e in a['events'])
        controller = [sum(x.values()) for x in segments]
        wall.append(dict(unit=u, motion=case['motion'], N=n, mode=mode,
            arm_order=0 if mode == 'A0' else meta['order'].index(mode)+1, cpu=meta['cpu'],
            A=pct(n, a['served']), events=len(a['events']), rebuilds=a['n_rebuild'],
            real_solver_s=solver, real_solver_cpu_s=sum(e['cpu_s'] for e in a['events']),
            wall_outer_s=a['elapsed'], controller_measured_s=sum(controller),
            other_including_recording_s=a['elapsed']-solver-sum(controller),
            ctrl_mean_ms=np.mean(controller)*1000, ctrl_p95_ms=np.quantile(controller,.95)*1000,
            ctrl_max_ms=max(controller)*1000, shifted_calls=sum(e['delay'] != e['base_delay']
                                                              for e in a['events']),
            **{k+'_s':sum(r.get(k,0) for r in segments) for k in
               ('topology','head','settle','damage','planning','bookkeeping')}))
    return trace, wall


def timing(items):
    traces, wall = [], []
    for case in items:
        if case['block'] == 0:
            trace, costs = clock_eff(case)
            traces.append(trace)
            wall.extend(costs)
    assert len(traces) == 30 and len(wall) == 150
    table(OUT / 'timing_units.csv', traces)
    table(OUT / 'timing_costs.csv', wall)
    effects = []
    for field in ('replay_difference', 'wall_difference', 'AA_signed', 'BB_signed', 'AA_abs', 'BB_abs'):
        for motion, stratum, q in selections(traces, field):
            effects.append(dict(motion=motion, stratum=stratum, contrast=field, **q))
    table(OUT / 'timing_pairs.csv', effects)
    costs = []
    for motion, n, mode in itertools.product(('M1','M2'), (100,200,400), ('A0','A','B')):
        z = [a for a in wall if a['motion']==motion and a['N']==n
             and (a['mode'] == 'A0' if mode == 'A0' else
                  (a['mode'].startswith(mode) and a['mode'] != 'A0'))]
        costs.append(dict(motion=motion, N=n, mode=mode, runs=len(z),
             **{k:np.mean([a[k] for a in z]) for k in ('ctrl_mean_ms','ctrl_p95_ms',
                'controller_measured_s','real_solver_s','wall_outer_s','other_including_recording_s',
                'topology_s','head_s','settle_s','damage_s','planning_s','bookkeeping_s')},
             maximum_tick_ms=max(a['ctrl_max_ms'] for a in z)))
    table(OUT / 'timing_costs_summary.csv', costs)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('experiment', choices=('fairness','timing'))
    mode = arg.parse_args().experiment
    (fairness if mode == 'fairness' else timing)(read(OUT / 'units.json'))

"""Measured six-arm closed-loop controllers, using the frozen R1/Q64 solvers."""
from copy import deepcopy
from math import ceil
from time import perf_counter

from feedback import SOURCE, TR_RUN, TRFeedback, synchronize as synchronize_lr
from p1_common import R, part
from strict_gate import StrictGate, complete, keyed


ARMS = ('Vs', 'O1s', 'O2s', 'O3s', 'TRrs', 'LRc')


def partition(obj):
    return part(R.snapshot(obj))


def lr_state(obj):
    return dict(cl=[(i, sorted(g), h) for i, (g, h) in obj.cl.items()], next_id=obj.next_id)


def run_single(arm, tr, c, unit, groups, heads, limit, *, native_delays=None):
    """The Q64 one-job queue, with committed state separate from the proposal."""
    from state_sync import fork, rehead, snapshot, synchronize

    def get_state(obj):
        return lr_state(obj) if arm == 'LRc' else snapshot(arm, obj)

    started = perf_counter()
    n = tr.N
    live = R.make_arms(dict(unit=unit, N=n, L=c[0], U=c[1], H=c[2]), arm)
    live.init_from(groups, heads, R.context(tr, 1, *c))
    current = part(zip(groups, heads, strict=True))
    assert partition(live) == current
    gate = StrictGate(n)
    frames, served, calls, launches, refreshments = [], [], [], [], []
    pending = None
    timings = dict(context_wall_s=0.0, fork_wall_s=0.0, sync_wall_s=0.0,
                   scoring_wall_s=0.0, snapshot_wall_s=0.0, refresh_wall_s=0.0)
    for t in range(1, limit + 1):
        check = R.Checker(tr.adjacency(t), *c)
        ctx = None

        def context():
            nonlocal ctx
            if ctx is None:
                begin = perf_counter()
                ctx = R.context(tr, t, *c)
                timings['context_wall_s'] += perf_counter() - begin
            return ctx

        if pending is not None and pending[0] <= t:
            _, cand, call, launch_ctx = pending
            proposal = call['proposal']
            if native_delays is None:
                output, outcome, accepted = gate.resolve_real(check, t, 'local', call['t_launch'],
                        current, proposal, call['id'], range(n), tr.keys[t])
                release_ctx = context()
                begin = perf_counter()
                if arm == 'LRc':
                    synchronize_lr(live, cand, output)
                    sync = {}
                else:
                    sync = synchronize(arm, live, cand, keyed(current), keyed(output), release_ctx,
                                       launch_ctx=launch_ctx, accepted=accepted)
                timings['sync_wall_s'] += perf_counter() - begin
                begin = perf_counter()
                gate.events[-1].update(feedback=sync, state_after=get_state(live))
                timings['snapshot_wall_s'] += perf_counter() - begin
            else:
                # E1 replay only: the frozen Q64 direct installation and a prescribed queue.
                live = cand
                output, outcome = proposal, 'installed'
            assert partition(live) == output, (arm, t, 'committed state after settlement')
            current = output
            call.update(outcome=outcome, resolved_at=t, release_graph_sha256=tr.keys[t])
            pending = None

        if native_delays is None:
            begin = perf_counter()
            refreshed = part((g, gate.incumbent(check, g, h)) for g, h in current)
            timings['refresh_wall_s'] += perf_counter() - begin
            if refreshed != current:
                release_ctx = context()
                begin = perf_counter()
                if arm == 'LRc':
                    synchronize_lr(live, live, refreshed)
                    sync = {}
                else:
                    sync = rehead(arm, live, keyed(current), keyed(refreshed), release_ctx)
                timings['sync_wall_s'] += perf_counter() - begin
                assert partition(live) == refreshed, (arm, t, 'committed state after head refresh')
                begin = perf_counter()
                refreshments.append(dict(t=t, old=current, output=refreshed, feedback=sync,
                                         state_after=get_state(live), graph_sha256=tr.keys[t]))
                timings['snapshot_wall_s'] += perf_counter() - begin
                current = refreshed
        frames.append(current)
        begin = perf_counter()
        served.append(gate.coverage(check, current))
        timings['scoring_wall_s'] += perf_counter() - begin

        if t < limit and pending is None:
            step_ctx = context()
            begin = perf_counter()
            ident = f'q{len(calls)}'
            launches.append(dict(t=t, kind='local', task=ident, frame=current,
                                 state=get_state(live), graph_sha256=tr.keys[t]))
            timings['snapshot_wall_s'] += perf_counter() - begin
            begin = perf_counter()
            cand = deepcopy(live) if arm == 'LRc' else fork(arm, live)
            timings['fork_wall_s'] += perf_counter() - begin
            wall, cpu = R.step_time(cand, step_ctx)
            delay = max(1, ceil(wall)) if native_delays is None else native_delays[len(calls)]
            begin = perf_counter()
            call = dict(id=ident, kind='local', t_launch=t, t_release=t+delay, delay=delay,
                        wall_s=wall, v_s=wall, cpu_s=cpu, queue_wait=0, launch_graph_sha256=tr.keys[t],
                        outcome='censored', resolved_at=None, cancelled_at=None,
                        proposal=partition(cand), state_proposed=get_state(cand), native_events=dict(cand.ev))
            timings['snapshot_wall_s'] += perf_counter() - begin
            pending = (t+delay, cand, call, step_ctx)
            calls.append(call)
    return finish(frames, served, calls, gate, launches, refreshments, timings, started)


# Use the frozen R1 instrumented TRrs control loop and the Q64 native solver.
# Instrumentation adds the independent measured duration and validates the existing queue.
TR_SOURCE = SOURCE
assert TR_SOURCE.count('math.ceil(w_scale * v)') == 2
TR_SOURCE = TR_SOURCE.replace('math.ceil(w_scale * v)', 'math.ceil(wall)')
_scope = TR_RUN.__globals__.copy()
exec(compile(TR_SOURCE, '<R2 measured TRrs feedback>', 'exec'), _scope)
run_q47 = _scope['run_q47']


class MeasureEveryCall:
    def solve(self, ident, t, inputs, work):
        return work()


class RegionalFeedback(TRFeedback):
    def __init__(self, tr):
        self.gate = StrictGate(tr.N)
        self.memo = MeasureEveryCall()
        self.launches, self.splits, self.refreshments = [], [], []
        self.tr = tr
        self.sync_wall_s = 0.0
        self.refresh_wall_s = 0.0
        self.snapshot_wall_s = 0.0

    def launch(self, t, kind, ident, ids, groups, heads, placeholders, singletons):
        begin = perf_counter()
        super().launch(t, kind, ident, ids, groups, heads, placeholders, singletons)
        self.launches[-1]['graph_sha256'] = self.tr.keys[t]
        self.snapshot_wall_s += perf_counter() - begin

    def stage_split(self, t, log, elapsed, cpu, groups, heads, placeholders, singletons):
        job = super().stage_split(t, log, elapsed, cpu, groups, heads, placeholders, singletons)
        job['call'].update(delay=job['rel']-t, queue_wait=0)
        return job

    def settle(self, chk, t, job, groups, heads, placeholders, singletons, head_due,
               single_info, singleton_log, next_id):
        call = job['call']
        call.update(resolved_at=t, release_graph_sha256=self.tr.keys[t])
        if 'proposal' not in job:
            call['outcome'] = 'failed'
            return next_id, 0, 0
        old_ids = {tuple(groups[i]): i for i in job['ids']}
        before = part((groups[i], heads[i]) for i in job['ids'] if i not in placeholders)
        proposal = part((g, h) for g, h in job['proposal'] if job['roles'][tuple(g)] != 'placeholder')
        nodes = {v for g in old_ids for v in g}
        output, outcome, _ = self.gate.resolve_real(chk, t, call['kind'], call['t_launch'],
                                              before, proposal, call['id'], nodes, self.tr.keys[t])
        begin = perf_counter()
        resolved = dict(complete(output, nodes))
        new_real = set(dict(output))
        kept = set()
        for g, i in old_ids.items():
            if g in resolved and (g in new_real) == (i not in placeholders):
                heads[i] = resolved[g]
                kept.add(g)
                continue
            del groups[i], heads[i]
            head_due.pop(i, None)
            placeholders.discard(i)
            singletons.discard(i)
            if i in single_info:
                singleton_log.append(dict(single_info.pop(i), t_merged=t, call=call['id'],
                                          region_nodes=len(nodes)))
        ids = {g: old_ids[g] for g in kept}
        for g, h in sorted(resolved.items()):
            if g in kept:
                continue
            ids[g] = next_id
            groups[next_id], heads[next_id] = list(g), h
            if g not in new_real:
                placeholders.add(next_id)
            elif job['roles'][g] == 'straggler':
                singletons.add(next_id)
                single_info[next_id] = dict(v=g[0], t_made=t, t_back=None)
            next_id += 1
        assert sum(map(len, groups.values())) == self.gate.n
        self.sync_wall_s += perf_counter() - begin
        call.update(outcome=outcome, proposal_real=proposal)
        begin = perf_counter()
        self.gate.events[-1]['state_after'] = [(i, groups[i], heads[i], i in placeholders, i in singletons)
                                              for i in sorted(ids.values())]
        self.snapshot_wall_s += perf_counter() - begin
        old_full = part((g, h) for g, h in self.gate.events[-1]['old'])
        old_full = complete(old_full, nodes)
        new_full = tuple(sorted(resolved.items()))
        move = R.MQR.migration([g for g, _ in old_full], [g for g, _ in new_full], len(nodes))
        hc = R.MQR.head_change_count([g for g, _ in old_full], [h for _, h in old_full],
                                    [g for g, _ in new_full], [h for _, h in new_full])
        call.update(migration=move, head_changes=hc)
        return next_id, move, hc

    def refresh(self, check, groups, heads):
        begin = perf_counter()
        changes = []
        for i, g in groups.items():
            head = self.gate.incumbent(check, g, heads[i])
            if head != heads[i]:
                changes.append((i, tuple(g), int(heads[i]), int(head)))
                heads[i] = head
        if changes:
            self.refreshments.extend(changes)
        self.refresh_wall_s += perf_counter() - begin
        return len(changes)


def run_regional(tr, meta, c, unit, groups, heads, limit):
    started = perf_counter()
    cfg = R.CONFIG['arms']['TRrs']
    assert cfg['w_scale'] == 1
    bridge = RegionalFeedback(tr)
    frames, refreshed = [], []

    def record(t, a, check, clusters):
        begin = perf_counter()
        frames.append(part(clusters))
        if bridge.refreshments:
            refreshed.append(dict(t=t, changes=bridge.refreshments, graph_sha256=tr.keys[t]))
            bridge.refreshments = []
        bridge.snapshot_wall_s += perf_counter() - begin

    def restart(a, xy, t):
        return R.R0m.start(a, xy, *c, tr.N, f'{unit}-t{t}', R.NAMESPACE,
                          dict(R.start_caps(tr.N), T=cfg['T'][str(tr.N)]))

    result, calls, ticks = run_q47(tr.adjacency, lambda t: tr.positions[t], tr.N, groups, heads,
        R.unit_seed(unit), L=c[0], U=c[1], H=c[2], gamma=R.gamma_of(meta), clk=R.Clock('measure'),
        repair=cfg['repair'], zero_latency=False, t_first=1, t_last=limit, on_tick=record,
        rule_g=cfg['rule_g'], region_budget=cfg['region_budget'],
        life=dict(positions=tr.positions, r=tr.r, horizon=cfg['horizon']), restart=restart,
        feedback=bridge, **R.arm_options('TRrs'))
    calls = sorted(calls + bridge.splits, key=lambda e: (e['t_launch'], e['id']))
    for e in calls:
        e['launch_graph_sha256'] = tr.keys[e['t_launch']]
        if e.get('proposal') is not None:
            free = set(e['free'])
            e['proposal_real'] = [(g, h) for g, h in e['proposal'] if len(g) != 1 or h not in free]
    timings = dict(sync_wall_s=bridge.sync_wall_s, refresh_wall_s=bridge.refresh_wall_s,
                   snapshot_wall_s=bridge.snapshot_wall_s)
    out = finish(frames, [tick['available_nodes'] for tick in ticks], calls, bridge.gate,
                 bridge.launches, refreshed, timings, started)
    out.update(native_controller=result, native_ticks=ticks)
    return out


def finish(frames, served, calls, gate, launches, refreshed, timings, started):
    timings.update(gate_wall_s=gate.wall_s, elapsed_wall_s=perf_counter()-started,
                   solver_wall_s=sum(call['wall_s'] for call in calls),
                   solver_cpu_s=sum(call['cpu_s'] for call in calls))
    timings['other_controller_wall_s'] = timings['elapsed_wall_s'] - sum(
        value for key, value in timings.items() if key not in ('elapsed_wall_s', 'solver_cpu_s'))
    return dict(frames=frames, served=served, calls=calls, installs=gate.events,
                launches=launches, head_refresh=refreshed, timings=timings)

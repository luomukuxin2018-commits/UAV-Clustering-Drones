"""Instrument the frozen controller in memory and replay common solver calls."""
import hashlib
import inspect
import math
import textwrap
from collections import defaultdict
from time import perf_counter

from common import LIMIT, R, canonical

LOCAL_FIELDS = (
    'v', 'wall', 'cpu', 'rec', 'new_groups', 'ell', 'stage', 'gs', 'lrec', 'stage_v',
    'trials', 'b3', 'grow', 'life_calls_cut', 'life_fallbacks',
    'life_fallback_proposals', 'life_fallback_skipped',
)
COUNTERS = LOCAL_FIELDS[-4:]


class Schedule:
    """Integer release ticks with optional recurring controller occupancy."""

    def __init__(self, tape=None, t_last=LIMIT):
        self.tape = tape
        self.t_last = t_last
        self.events = []

    def delay(self, t, start, v):
        base = max(1, math.ceil(v))
        cost = 0.0
        remaining = v
        s = start
        if self.tape is not None:
            while s <= self.t_last:
                reserved = self.tape[s - 1]
                assert 0 <= reserved < 1
                cost += reserved
                capacity = 1 - reserved
                if remaining <= capacity:
                    break
                remaining -= capacity
                s += 1
                if remaining == 0:
                    break
        delay = max(1, math.ceil(v + cost))
        self.events.append(dict(t=t, start=start, seconds=v, base_delay=base,
                                delay=delay, release=start + delay, controller_s=cost))
        return delay


class Controller:
    def __init__(self, schedule, memo=None, replay_only=False):
        self.schedule = schedule
        self.memo = memo
        self.replay_only = replay_only
        self.keys = []
        self.hits = []
        self.outputs = []
        self.segments = []

    def begin(self):
        self.row = defaultdict(float)
        self.now = perf_counter()

    def mark(self, name):
        now = perf_counter()
        self.row[name] += now - self.now
        self.now = now

    def resume(self):
        self.now = perf_counter()

    def finish(self):
        self.mark('bookkeeping')
        self.segments.append(dict(self.row))

    def solve(self, fn, key):
        if self.memo is None:
            self.hits.append(False)
            result = fn()
        elif key in self.memo:
            self.hits.append(True)
            data, recorded_key = self.memo[key]
            self.keys.append(recorded_key)
            self.outputs.append(data['new_groups'])
            return data
        else:
            assert not self.replay_only, ('unexpected task on replay', key)
            self.hits.append(False)
            result = fn()
        label = hashlib.sha256(repr(key).encode('ascii')).hexdigest()
        self.keys.append(label)
        self.outputs.append(result['new_groups'])
        if self.memo is not None:
            self.memo[key] = result, label
        return result


def instrument():
    source = inspect.getsource(R.MQR.run_q47)

    def replace(old, new, count=1):
        nonlocal source
        assert source.count(old) == count, old
        source = source.replace(old, new)

    def extract(indent, last, fields, key, prelude='', postlude=''):
        nonlocal source
        pad = ' ' * indent
        first = '\n' + pad + 'start = time.perf_counter(); c0 = time.process_time()'
        a = source.rindex(first) + 1
        b = source.index(last + '\n', a) + len(last + '\n')
        inner = textwrap.dedent(source[a:b])
        compact = ('rec = clk.record()\n'
                   'stage_v = dict(maintainer.last_stage_v_s)\n'
                   'trials = list(maintainer.last_trials or [])\n'
                   "b3 = getattr(maintainer, 'last_b3', None)\n"
                   "grow = getattr(maintainer, 'last_grow', None)\n"
                   if indent == 16 else 'rec = clk.record()\n')
        wrapped = (pad + 'probe.mark("planning")\n'
                   + pad + 'def compute():\n'
                   + textwrap.indent(prelude + inner + compact
                                     + 'return dict(' + ', '.join(
                                         f'{k}={k}' for k in fields) + ')\n', pad + '    ')
                   + pad + 'data = probe.solve(compute, ' + key + ')\n'
                   + ''.join(pad + f'{k} = data[{k!r}]\n'
                             for k in fields if k not in COUNTERS)
                   + textwrap.indent(postlude, pad)
                   + pad + 'probe.resume()\n')
        source = source[:a] + wrapped + source[b:]

    replace('skip_cached, trig, restart):', 'skip_cached, trig, restart, probe):')
    replace('        a, xy = adjacency(t), positions(t)', '        probe.begin()\n        a, xy = adjacency(t), positions(t)')
    replace('        # 1 settle', '        probe.mark("topology")\n        # 1 settle')
    replace('        # 2 head changes', '        probe.mark("settle")\n        # 2 head changes')
    replace('        # 3 record', '        probe.mark("head")\n        # 3 record')
    replace('        if on_tick is not None: on_tick(t, a, chk, real_clusters())',
            '        if on_tick is not None: on_tick(t, a, chk, real_clusters())\n        probe.resume()')
    replace('        # 4 regions', '        probe.mark("damage")\n        # 4 regions')
    replace('        ticks.append(tick)', '        ticks.append(tick)\n        probe.finish()')

    extract(12, '            new_groups = [sorted(int(x) for x in g) for g, _ in out[\'groups\']]',
            ('v', 'wall', 'cpu', 'rec', 'new_groups', 'out'), '("rebuild", t)')
    extract(16, '                new_groups = [sorted(nodes[i] for i in g) for g in gs] if gs is not None else None',
            LOCAL_FIELDS,
            '("local", t, seed_r, tuple(nodes), tuple(map(tuple, groups_local)), ell is not None)',
            'ell = ell_previous\n' + ''.join(f'{k} = 0\n' for k in COUNTERS),
            ''.join(f'{k} += data[{k!r}]\n' for k in COUNTERS))
    replace('                probe.mark("planning")', '                ell_previous = ell\n                probe.mark("planning")')
    # Record each solver clock once, inside the memoized block.
    replace('            rec = clk.record()\n            call', '            call')
    replace('                rec = clk.record()\n                call', '                call')
    replace('delay = max(1, math.ceil(w_scale * v)); rel = t + delay; busy_until = rel',
            'delay = probe.schedule.delay(t, t, w_scale * v); rel = t + delay; busy_until = rel')
    replace('delay = max(1, math.ceil(w_scale * v))',
            'delay = probe.schedule.delay(t, max(t, busy_until), w_scale * v)')
    replace('stage_v_s=dict(maintainer.last_stage_v_s),\n                            trials=list(maintainer.last_trials or [])',
            'stage_v_s=stage_v,\n                            trials=trials')
    replace("b3=getattr(maintainer, 'last_b3', None),\n                            grow=getattr(maintainer, 'last_grow', None)",
            'b3=b3,\n                            grow=grow')
    replace('stage_v=dict(maintainer.last_stage_v_s)))', 'stage_v=stage_v))')
    scope = vars(R.MQR).copy()
    exec(compile(source, '<P0 read-only Q64 controller>', 'exec'), scope)
    return scope['run_q47'], source


RUN, SOURCE = instrument()


def run(tr, r, c, u, g, h, tape=None, memo=None, replay_only=False, limit=LIMIT, native=False):
    schedule = Schedule(tape, limit)
    probe = Controller(schedule, memo, replay_only)
    frames = []
    cfg = R.CONFIG['arms']['TRrs']

    def record(t, a, check, clusters):
        frames.append(canonical(clusters))

    def restart(a, xy, t):
        return R.R0m.start(a, xy, *c, tr.N, f'{u}-t{t}', R.NAMESPACE,
                           dict(R.start_caps(tr.N), T=cfg['T'][str(tr.N)]))

    kw = dict(L=c[0], U=c[1], H=c[2], gamma=R.gamma_of(r), clk=R.Clock('measure'),
              repair=cfg['repair'], zero_latency=False, t_first=1, t_last=limit,
              on_tick=record, rule_g=cfg['rule_g'], region_budget=cfg['region_budget'],
              life=dict(positions=tr.positions, r=tr.r, horizon=10), restart=restart,
              **R.arm_options('TRrs'))
    runner = R.MQR.run_q47 if native else RUN
    if not native:
        kw['probe'] = probe
    begin = perf_counter()
    result, calls, ticks = runner(tr.adjacency, lambda t: tr.positions[t], tr.N,
                                  g, h, R.unit_seed(u), **kw)
    elapsed = perf_counter() - begin

    events = []
    for i, (a, entry) in enumerate(zip(calls, schedule.events, strict=not native)):
        assert a['t_launch'] == entry['t'] and a['t_release'] == entry['release']
        events.append(dict(entry, task=probe.keys[i], source_reused=probe.hits[i],
                           proposal=probe.outputs[i], kind=a['kind'], outcome=a['outcome'],
                           stage=a['returned_stage'], wall_s=a['wall_s'], cpu_s=a['cpu_s'],
                           valid_after_check=a.get('n_new_illegal'), resolved=a['resolved_at'],
                           cancelled=a['cancelled_at'], nodes=a['region_nodes'],
                           queue_wait=a['queue_wait'], stage_v_s=a['stage_v_s']))
    if native:
        events = calls
    return dict(frames=frames, served=[t['available_nodes'] for t in ticks],
                segments=probe.segments, events=events, elapsed=elapsed,
                n_rebuild=result['rebuilds']['launched'], n_splits=result['splits'])

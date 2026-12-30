"""Generate and run paired 400-node, 1200-tick native scenarios."""
import argparse
import copy
import itertools
import multiprocessing
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import (CORES, LIMIT, NAMESPACE, OUT, R, STRESS_CONSTRAINT,
                       assert_partition, hashbytes, inputs, np, part, psutil, read, write)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import timing as p0_timing


def native_source():
    s = p0_timing.SOURCE
    keys = {
        '("rebuild", t)': '("rebuild", t, probe.graph_keys[t])',
        'tuple(map(tuple, groups_local)), ell is not None)': (
            'tuple(map(tuple, groups_local)), ell is not None, probe.graph_keys[t])'),
    }
    for old, new in keys.items():
        assert s.count(old) == 1
        s = s.replace(old, new)
    scope = vars(R.MQR).copy()
    exec(compile(s, '<400 native paired TRrs>', 'exec'), scope)
    return scope['run_q47'], s


NATIVE, SOURCE = native_source()
FIRST, LAST = 301, 900
VERTICAL = (.23, .42, .61, .80)
HORIZONTAL = (.27, .51, .75)
OPENINGS = ((.20, .30), (.60, .70))


def aperture(along):
    return np.logical_or.reduce([(along >= low) & (along <= high)
                                 for low, high in OPENINGS])


def panels(xy, i, j, bounds):
    a = xy[i] / bounds
    b = xy[j] / bounds
    d = b - a
    cut = np.zeros(len(i), bool)
    for axis, walls in enumerate((VERTICAL, HORIZONTAL)):
        for wall in walls:
            crossing = ((a[:, axis] < wall) & (b[:, axis] >= wall) |
                        (b[:, axis] < wall) & (a[:, axis] >= wall))
            inds = np.flatnonzero(crossing)
            other = 1-axis
            fraction = (wall - a[inds, axis]) / d[inds, axis]
            along = a[inds, other] + fraction * d[inds, other]
            cut[inds] |= ~aperture(along)
    return cut


def disks(tr, t, i, j):
    if 'holes' not in tr.arrays:
        return 0
    p, q = tr.positions[t, i], tr.positions[t, j]
    d = q-p
    denom = (d*d).sum(axis=1)
    bad = np.zeros(len(i), bool)
    for center in tr.arrays['holes']:
        k = np.divide(((center-p)*d).sum(axis=1), denom,
                      out=np.zeros_like(denom), where=denom > 0).clip(0, 1)
        bad |= np.square(p + k[:, None]*d - center).sum(axis=1) <= tr.arrays['hole_radius']**2
    return int(bad.sum())


def graph_stats(a, c, edges):
    _, labels = connected_components(csr_matrix(a), directed=False)
    sizes = np.bincount(labels)
    low, high, _ = c
    k = sizes // low
    bound = np.minimum(sizes, k*high)
    return dict(edges=edges, largest=int(sizes.max()), islands=int(np.sum(sizes==1)),
                components=len(sizes), size_bound=int(bound.sum()))


class Graphs:
    def __init__(self, tr, frames, keys):
        self.positions, self.r, self.N = tr.positions, tr.r, tr.N
        self.frames, self.keys = frames, keys

    def adjacency(self, t):
        return self.frames[t]


def scenarios(tr):
    rows = []
    base, strong, base_keys, strong_keys = [], [], [], []
    for t in range(LIMIT + 1):
        a = tr.adjacency(t)
        i, j = np.where(np.triu(a, 1))
        base.append(a)
        base_keys.append(hashbytes(np.packbits(a)))
        active = FIRST <= t <= LAST
        b = a
        mild = 0
        removed = 0
        s0 = graph_stats(a, STRESS_CONSTRAINT, len(i))
        if active:
            mask = panels(tr.positions[t], i, j, tr.arrays['region'])
            b = a.copy()
            b[i[mask], j[mask]] = b[j[mask], i[mask]] = False
            mild = disks(tr, t, i, j)
            removed = int(mask.sum())
        strong.append(b)
        strong_keys.append(base_keys[-1] if b is a else hashbytes(np.packbits(b)))
        s1 = graph_stats(b, STRESS_CONSTRAINT, len(i)-removed) if b is not a else s0
        rows.append(dict(t=t, active=active, panels=removed, disks=mild, base=s0, strong=s1))
    return (Graphs(tr, base, base_keys), Graphs(tr, strong, strong_keys)), rows


def lr_native(tr, meta, constraint, u, g, h, cache, limit):
    n = tr.N
    obj = R.make_arms(dict(unit=u, N=n, L=constraint[0], U=constraint[1], H=constraint[2]), 'LRc')
    obj.init_from(g, h, R.context(tr, 1, *constraint))
    frames, served, calls = [], [], []
    pending = None
    begin = perf_counter()
    for t in range(1, limit+1):
        if pending is not None and pending[0] == t:
            _, obj = pending
            calls[-1]['outcome'] = 'installed'
            calls[-1]['resolved'] = t
            pending = None
        frame = part(R.snapshot(obj))
        frames.append(frame)
        check = R.Checker(tr.adjacency(t), *constraint)
        served.append(sum(len(m) for m, head in frame if check.head_ok(m, head)))
        if t < limit and pending is None:
            context = R.context(tr, t, *constraint)
            state = tuple((key, tuple(sorted(g)), h) for key, (g, h) in obj.cl.items())
            key = (t, tr.keys[t], state, obj.next_id)
            hit = key in cache
            if not hit:
                candidate = copy.deepcopy(obj)
                wall, cpu = R.step_time(candidate, context)
                cache[key] = candidate, wall, cpu
            candidate, wall, cpu = cache[key]
            release = t + max(1, ceil(wall))
            pending = release, candidate
            calls.append(dict(t=t, release=release, kind='local', matched=hit,
                              task=hashbytes(repr(key).encode()), seconds=wall, wall_s=wall,
                              cpu_s=cpu, stage='LRc', proposal=part(R.snapshot(candidate)),
                              outcome='censored', resolved=None, cancelled=None))
    return dict(frames=frames, served=served, calls=calls, elapsed=perf_counter()-begin)


def tr_native(tr, meta, c, u, g, h, cache, limit):
    schedule = p0_timing.Schedule(t_last=limit)
    probe = p0_timing.Controller(schedule, cache)
    probe.graph_keys = tr.keys
    frames = []
    cfg = R.CONFIG['arms']['TRrs']

    def record(t, a, check, clusters):
        frames.append(part(clusters))

    def restart(a, xy, t):
        return R.R0m.start(a, xy, *c, tr.N, f'{u}-t{t}', R.NAMESPACE,
                           dict(R.start_caps(tr.N), T=cfg['T'][str(tr.N)]))

    begin = perf_counter()
    result, calls, ticks = NATIVE(tr.adjacency, lambda t: tr.positions[t], tr.N, g, h,
        R.unit_seed(u), L=c[0], U=c[1], H=c[2], gamma=R.gamma_of(meta),
        clk=R.Clock('measure'), repair=cfg['repair'], zero_latency=False, t_first=1,
        t_last=limit, on_tick=record, rule_g=cfg['rule_g'], region_budget=cfg['region_budget'],
        life=dict(positions=tr.positions, r=tr.r, horizon=10), restart=restart, probe=probe,
        **R.arm_options('TRrs'))
    elapsed = perf_counter()-begin
    events = []
    for i, (raw, e) in enumerate(zip(calls, schedule.events, strict=True)):
        assert (e['t'], e['release']) == (raw['t_launch'], raw['t_release'])
        events.append(dict(t=e['t'], release=e['release'], kind=raw['kind'],
            matched=probe.hits[i], task=probe.keys[i], seconds=e['seconds'],
            wall_s=raw['wall_s'], cpu_s=raw['cpu_s'], stage=raw['returned_stage'],
            proposal=probe.outputs[i], outcome=raw['outcome'], resolved=raw['resolved_at'],
            cancelled=raw['cancelled_at']))
    return dict(frames=frames, served=[x['available_nodes'] for x in ticks],
                calls=events, elapsed=elapsed, triggers=result['triggers'],
                rule_g_splits=result['splits'])


def record_start(trace, meta, u):
    c = STRESS_CONSTRAINT
    a = trace.adjacency(1)
    begin = perf_counter()
    life = R.LL.lifetimes(trace.positions, 1, trace.r, a, 10)
    groups, heads, _, _ = R.LL.start_life(a, trace.positions[1], life, *c, trace.N,
                   u, R.NAMESPACE, R.start_caps(trace.N), 10)
    chk = R.Checker(a,*c)
    assert all(chk.head_ok(g,h) for g,h in zip(groups,heads,strict=True))
    snapshot = part(zip(groups, heads))
    assert_partition(snapshot, trace.N)
    return dict(groups=[list(map(int,g)) for g in groups], heads=list(map(int,heads)),
                covered=sum(map(len, groups)), wall_s=perf_counter()-begin)


def run_case(case, cpu):
    motion, family, block = case
    stage = OUT / 'stress_raw' / f'{motion}-{family}-b{block}'
    filename = stage / 'input.npz'
    mid = stage / 'initial.json'
    print('start', cpu, motion, family, block, flush=True)
    if not filename.exists():
        T = R.T
        T.NS_SEED, T.SPLIT, T.BLOCK = NAMESPACE, 'test', block
        arr, meta, start = T.make_trace(motion, 400, family, 12, ticks=LIMIT+1)
        stage.mkdir(parents=True, exist_ok=True)
        tmp = stage / 'input.tmp'
        T.save_npz(tmp, arr, meta)
        tmp.replace(filename)
    tr = R.T.Trace(filename)
    meta = tr.meta
    assert meta['namespace'] == NAMESPACE and meta['block'] == block
    u = inputs.uid(meta, STRESS_CONSTRAINT)
    if not mid.exists():
        write(mid, record_start(tr,meta,u))
    init = read(mid)
    print('boot', cpu, motion, family, block, init['covered'], round(init['wall_s'],2), flush=True)
    variants, stats = scenarios(tr)
    write(stage / 'graph.json.gz', dict(trace_sha256=inputs.sha(filename), rows=stats,
          panels=dict(x=VERTICAL,y=HORIZONTAL,openings=OPENINGS,first=FIRST,last=LAST)))
    first = (block + (motion=='M2') + (family=='holes')) % 2
    case_order = ('strong','base') if first else ('base','strong')
    methods = ('LRc','TRrs') if first else ('TRrs','LRc')
    for arm in methods:
        run = tr_native if arm=='TRrs' else lr_native
        memo = {}
        records = {}
        for condition in case_order:
            raw = run(variants[int(condition=='strong')], meta, STRESS_CONSTRAINT, u,
                      init['groups'], init['heads'], memo, LIMIT)
            assert len(raw['frames']) == len(raw['served']) == LIMIT
            for frame in raw['frames']:
                assert_partition(frame, tr.N)
            records[condition] = raw
            write(stage / f'{arm}_{condition}.json.gz', dict(**raw, method=arm,
                  condition=condition, cpu=cpu, order=case_order, source=meta['id']))
            print('finish',cpu,motion,family,block,arm,condition,
                  round(raw['elapsed'],2),len(raw['calls']),flush=True)
        a,b = records['base'], records['strong']
        assert a['frames'][:FIRST-1] == b['frames'][:FIRST-1]
        assert a['served'][:FIRST-1] == b['served'][:FIRST-1]
    write(stage / 'complete.json', dict(cpu=cpu, order=case_order, methods=methods))
    print('done', cpu, motion, family, block, flush=True)


def lane(cpu, cases):
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity() == [cpu]
    for case in cases:
        if not (OUT/'stress_raw'/f'{case[0]}-{case[1]}-b{case[2]}'/'complete.json').exists():
            run_case(case,cpu)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cores', nargs='+', type=int, default=CORES)
    args = p.parse_args()
    cores = tuple(args.cores)
    assert len(set(cores)) == len(cores) and set(cores) <= set(psutil.Process().cpu_affinity())
    cases = list(itertools.product(('M2','M1'), ('holes','uniform_rgg'), range(3)))
    write(OUT/'stress_design.json', dict(cases=cases, limit=LIMIT, LUH=STRESS_CONSTRAINT,
          namespace=NAMESPACE, cores=cores, p0_wrapper_sha256=hashbytes(SOURCE.encode()),
          original_source=inputs.sha(R.MQR.__file__), platform=platform.platform(),
          python=sys.version, numpy=np.__version__))
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=len(cores)) as pool:
        jobs = [pool.submit(lane,cpu,cases[i::len(cores)]) for i,cpu in enumerate(cores)]
        for f in jobs:
            f.result()
    print('stress complete', round(perf_counter()-begin,2), flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()


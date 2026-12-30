"""Q50 W runner: frozen controllers, configuration-only ablations, three starts. Fixed Q41 probe (D1)."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
import argparse, collections, hashlib, json, math, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import traces as T
import methods as M
from bhcm.maintenance2 import Checker
import metrics as X
import r0 as R0m
import lifelib as LL
import multisite_q44 as MQ44
import multisite_q47w as MQR
from vmasc import VMaSC
import q38check as QC
from bhcm.det.clock import Clock

from q41lib import (CONFIG, NAMESPACE, MANIFEST, MANIFEST_SHA256, RAW, HOST, now, sha, log, jdump, jload, units, parse_unit, load_trace,
                    start_caps, unit_seed, gamma_of, partition_file, excluded)

T1 = CONFIG['t_first']
RIVALS = ('V',) + tuple(f'Vg{i:02d}' for i in range(24))
R_ARMS = ('Rf0', 'Rf64', 'Rf16', 'Rf4', 'Rs')
RUN_ARMS = R_ARMS + ('W0', 'W1', 'W2', 'W5', 'W0F', 'W5F')
TRIGGER_ARMS = ('W1',)
MODES = 'W'
WALL = 'W'
SRV = CONFIG['server']


def run_dir_name(run, rep):
    assert run.endswith('W') and rep is not None and int(rep) >= 1
    return f'{run}_r{int(rep)}'


# ---------------------------------------------------------------------------------------------- pinning and steal
def pin(cpu):
    """Pin this process to one logical CPU (Linux); returns the affinity after pinning."""
    if cpu is not None: os.sched_setaffinity(0, {int(cpu)})
    return sorted(os.sched_getaffinity(0))


def wall_guard(cpu, platform=None):
    """W and Y only on Linux with an affinity of exactly one CPU (plan d6 section 7), else refuse."""
    platform = platform or sys.platform
    if not platform.startswith('linux'): raise SystemExit(f'refused: W/Y runs only on Linux (this is {platform})')
    aff = pin(cpu)
    if len(aff) != 1: raise SystemExit(f'refused: W/Y runs need one pinned CPU, affinity {aff}')
    return aff[0]


def steal_count(text, cpu):
    """Steal count of logical CPU `cpu` in /proc/stat text: the 8th number on its 'cpuN' line (USER_HZ units)."""
    key = f'cpu{int(cpu)}'
    for line in text.splitlines():
        f = line.split()
        if f and f[0] == key: return int(f[8])
    raise ValueError(f'{key} not in /proc/stat')


def tick_void(d_steal, d_wall, clk_tck):
    """Plan 4.1: a tick whose steal is >= steal_min_s (20 ms) and more than steal_pct_max (5 %) of its wall time."""
    s = d_steal / clk_tck
    return s >= SRV['steal_min_s'] - 1e-12 and 100. * s / max(d_wall, 1e-9) > SRV['steal_pct_max']


class StealTicks:
    """Per-tick wall seconds and steal counts of the pinned CPU, read in the tick callback (outside every call window)."""

    def __init__(self, cpu, read=None):
        self.cpu = cpu; self.read = read or (lambda: Path('/proc/stat').read_text())
        self.clk_tck = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
        self.rows = []; self.void_ticks = []
        self.last_s = steal_count(self.read(), cpu); self.last_w = time.perf_counter()

    def tick(self, t):
        s = steal_count(self.read(), self.cpu); w = time.perf_counter()
        ds, dw = s - self.last_s, w - self.last_w; self.last_s, self.last_w = s, w
        self.rows.append([int(t), round(dw, 6), int(ds)])
        if tick_void(ds, dw, self.clk_tck): self.void_ticks.append(int(t))

    def report(self):
        return dict(cpu=self.cpu, clk_tck=self.clk_tck, steal_total_s=sum(r[2] for r in self.rows) / self.clk_tck,
                    void_ticks=self.void_ticks, void=bool(self.void_ticks), rule=f"tick steal >= {SRV['steal_min_s']} s and > {SRV['steal_pct_max']} % of its wall")


def peak_rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.


# ---------------------------------------------------------------------------------------------- measure-mode records
def compact_clock(rec):
    """Measure-mode Clock.record() -> wall_window_s, per-op [count, sum s, sum sq] (sizes pooled), hits, milps."""
    assert 'wall_window_s' in rec and isinstance(rec['ops'], list), 'not a measure-mode clock record'
    ops = {}
    for op, _size, n, s, ss in rec['ops']:
        o = ops.setdefault(op, [0, 0., 0.]); o[0] += int(n); o[1] += float(s); o[2] += float(ss)
    return dict(wall_window_s=rec['wall_window_s'], ops=ops, hits=dict(rec['hits']), milps=list(rec['milps']))


def compact_calls(calls):
    for c in calls:
        c['clock'] = compact_clock(c['clock']); c['milp_v'] = None
    return calls


def check_manifest():
    assert sha(MANIFEST) == MANIFEST_SHA256


def file_shas():
    return dict(q55run_sha256=sha(HERE / 'q55run.py'), vmasc_sha256=sha(HERE / 'vmasc.py'),
                selection_sha256=sha(HERE / 'selection.json') if (HERE / 'selection.json').exists() else None, lifelib_sha256=sha(HERE / 'lifelib.py'),
                config_sha256=sha(HERE / 'config.json'), manifest_sha256=sha(MANIFEST),
                upload_manifest_sha256=sha(HERE / 'upload_manifest.json'))


def check_selection(outdir, started_at):
    selected = jload(HERE / 'selection.json')
    assert all(u.startswith('dev-q47-') for u in selected['source_units'])
    assert sha(HERE / 'selection.json') == jload(Path(outdir) / 'plan.json')['selection_sha256']
    assert selected['created_at'] < started_at


def arm_options(arm):
    c = CONFIG['arms'][arm]
    if arm in R_ARMS: return dict(reelect_now=c['reelect_now'])
    selector = c['trig']
    trig = None if selector is None else dict(CONFIG['trig_rebuild'])
    if selector == 'forced': trig['frac'] = CONFIG['check_frac']['forced']
    return dict(reelect_now=c['reelect_now'], skip_cached=c['skip_cached'], trig=trig, w_scale=c['w_scale'])


def resolved_parameters(arm):
    if arm in RIVALS:
        k = int(arm[2:]) if arm.startswith('Vg') else jload(HERE / 'selection.json')['V']['grid_index']
        return dict(CONFIG['arms']['V'], params=dict(CONFIG['vmasc_grid'][k], **CONFIG['vmasc_timers']))
    c = dict(CONFIG['arms'][arm])
    if arm not in R_ARMS: c['trig'] = arm_options(arm)['trig']
    return c


def budget(arm, row):
    if arm == 'Rs': return jload(HERE / 'selection.json')['R'][row['mobility']][str(row['N'])]['T']
    if arm in R_ARMS: return CONFIG['arms'][arm]['T'][str(row['N'])]
    return start_caps(row['N'])['T']


def recorded_calls(arm, calls):
    # Authorized D3: R never cancels. Preserve the frozen controller and reader.
    if arm in R_ARMS:
        for call in calls: call['cancelled_at'] = None
    return calls


def make_arms(meta, names):
    return {a: VMaSC(meta['L'], meta['U'], meta['H'], **resolved_parameters(a)['params']) for a in names}


def context(tr, t, L, U, H):
    xy = tr.positions[t]; vel = xy - tr.positions[t - 1] if t else np.zeros_like(xy)
    acc = vel - (tr.positions[t - 1] - tr.positions[t - 2]) if t > 1 else np.zeros_like(xy)
    return M.Ctx(t, tr.adjacency(t), xy, vel, acc, tr.r, L, U, H)


def scene_of(tr, L, U, H):
    scenes = []; ex = np.zeros(tr.positions.shape[:2], bool); prev = None
    for t, xy in enumerate(tr.positions):
        inr = ((xy[:, None] - xy[None]) ** 2).sum(-1) <= tr.r * tr.r
        np.fill_diagonal(inr, False)
        sc, ex[t] = X.scene(tr.adjacency(t), prev, inr, L, U, H)
        sc['t'] = t; scenes.append(sc); prev = inr
    return scenes, ex


def snapshot(arm):
    return [(list(g), int(h)) for g, h in arm.clusters()]


def step_time(arm, ctx):
    c0 = time.process_time(); w0 = time.perf_counter()
    arm.step(ctx)
    v = time.perf_counter() - w0; cpu = time.process_time() - c0
    return v, cpu


def init_time(arm, ctx):
    c0 = time.process_time(); w0 = time.perf_counter()
    arm.init(ctx)
    return time.perf_counter() - w0, time.process_time() - c0


def arm_loop(arm, tr, L, U, H, mode, scenes, ex, tick_callback=None):
    ticks = len(tr.positions); rec = X.Recorder(tr.N, L, U, H, ticks)
    w_init, c_init = init_time(arm, context(tr, 0, L, U, H))
    installed = snapshot(arm); pending = None; steps = []; busy = 0; outside = 0
    s, s2, cid, head, _ = X.tick(Checker(tr.adjacency(0), L, U, H), tr.N, L, U, installed)
    rec.served[0], rec.served2[0], rec.cid[0], rec.head[0] = s, s2, cid, head
    for t in range(1, ticks):
        if pending is not None and pending[0] <= t:
            installed = pending[1]; pending = None
        # D0 is exercised only by the required zero-delay synthetic reference test.
        if mode == 'D0':
            v, cpu = step_time(arm, context(tr, t, L, U, H)); installed = snapshot(arm)
        chk = Checker(tr.adjacency(t), L, U, H)
        sc = scenes[t]; outside += sum(h not in g for g, h in installed)
        rec.add(t, chk, installed, sc['cap'], sc['cap_ex'])
        if mode != 'D0' and t < ticks - 1:
            if pending is None:
                v, cpu = step_time(arm, context(tr, t, L, U, H))
                delay = max(1, math.ceil(v)) if mode == 'W' else {'D1': 1, 'D2': 2}[mode]
                pending = (t + delay, snapshot(arm))
                steps.append(dict(t=t, v_s=v, cpu_s=cpu, delay=delay, ev=dict(arm.ev)))
            else:
                busy += 1
        if tick_callback is not None: tick_callback(t)
    return rec, steps, dict(wall_s=w_init, cpu_s=c_init), busy, outside


def timing_of(steps):
    v = [s['v_s'] for s in steps]; d = [s['delay'] for s in steps]
    return dict(steps=len(steps), v_median_ms=1000*float(np.median(v)), v_mean_ms=1000*float(np.mean(v)),
                v_p99_ms=1000*float(np.quantile(v, .99)), v_max_ms=1000*max(v), T=sum(v),
                compute_share=sum(v)/300, delay_ge2_steps=sum(x >= 2 for x in d),
                delay_ge2_share=sum(x >= 2 for x in d)/len(d), delay_max=max(d),
                delay_counts=dict(collections.Counter(d)))


# ---------------------------------------------------------------------------------------------- start
def load_start(uid, outdir, arm):
    d = Path(outdir) / uid / f'start_{arm}'; p = jload(d / 'partition.json'); s = jload(d / 'start.json')
    assert sha(d / 'partition.json') == s['partition_sha256']
    source = CONFIG['dev']['start_from'] if NAMESPACE == CONFIG['dev']['namespace'] else ROOT / 'Q50_补充测试_对手加修复与部件消融' / 'server_pull/all/raw/srv_formal'
    ref = jload(Path(source) / uid / 'TRW_r1/result.json')
    assert s['partition_sha256'] == ref['start']['partition_sha256']
    return p['groups'], p['heads'], s


def probe(cpu=None):
    """Plan 4.1 probe and filler: the G start of the fixed check unit (count version), wall time and partition hash."""
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    aff = pin(cpu) if cpu is not None else None
    uid = SRV['probe_unit']; row, L, U, H = probe_unit(uid); tr = load_trace(row); a1, xy1 = tr.adjacency(1), tr.positions[1]
    caps = probe_caps(row['N']); w0 = time.perf_counter(); c0 = time.process_time()
    out = R0m.start(a1, xy1, L, U, H, row['N'], uid, 'bhcm-q41-dev-20261031', caps)
    wall, cpu_s = time.perf_counter() - w0, time.process_time() - c0
    part = dict(groups=[sorted(int(v) for v in g) for g, _ in out['groups']], heads=[int(h) for _, h in out['groups']])
    h = hashlib.sha256(json.dumps(part, separators=(',', ':')).encode()).hexdigest()
    print(json.dumps(dict(probe=uid, wall_s=wall, cpu_s=cpu_s, partition_sha256=h, cpus=aff, at=time.time())), flush=True)

def probe_caps(N):
    c = CONFIG['probe_start']
    return dict(A1=c['A1'], A2=c['A2'], T=c['T_ref'][str(N)], m=math.inf if c['m'] is None else c['m'])


def probe_unit(uid):
    tid, cons = uid.rsplit('-L', 1); L, rest = cons.split('U'); U, H = rest.split('H')
    rows = jload(ROOT / 'Q41_链路寿命维护检验_开发集' / 'traces_manifest_dev.json')['rows']
    row = next(r for r in rows if r['id'] == tid)
    return row, int(L), int(U), int(H)


# ---------------------------------------------------------------------------------------------- one run
def run_one(uid, run, outdir, rep=None, cpu=None, t_last=None):
    check_manifest()
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    arm, mode = run[:-1], run[-1]
    if arm in RIVALS: return run_rival(uid, run, outdir, rep, cpu, t_last)
    assert arm in RUN_ARMS and mode in MODES, run
    name = run_dir_name(run, rep)
    the_cpu = wall_guard(cpu)
    c_unit = time.process_time(); w0 = time.perf_counter(); started_at = time.time()
    if arm == 'Rs': check_selection(outdir, started_at)
    cfg = CONFIG['arms'][arm]; start_arm = cfg['start']
    horizon = None if arm in R_ARMS else cfg['horizon']
    row, L, U, H = parse_unit(uid); tr = load_trace(row); N = tr.N; ticks = tr.positions.shape[0] if t_last is None else t_last + 1
    groups, heads, sinfo = load_start(uid, outdir, start_arm)
    rec = X.Recorder(N, L, U, H, ticks); scene = []; ex = np.zeros((ticks, N), bool); cpu_t = []; state = dict(prev=None, c=time.process_time())
    st = StealTicks(the_cpu)
    def on_tick(t, a, chk, clusters):
        if st is not None: st.tick(t)
        xy = tr.positions[t]; d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1); inr = d2 <= tr.r * tr.r; np.fill_diagonal(inr, False)
        sc, exm = X.scene(a, state['prev'], inr, L, U, H); state['prev'] = inr; sc['t'] = t; scene.append(sc); ex[t] = exm
        rec.add(t, chk, clusters, sc['cap'], sc['cap_ex'])
        c = time.process_time(); cpu_t.append(round(c - state['c'], 5)); state['c'] = c
    ver = QC.Verifier(L, U, H)
    clk = Clock('measure')
    kw = dict(L=L, U=U, H=H, gamma=gamma_of(row), clk=clk, repair=CONFIG['arms'][arm]['repair'], zero_latency=cfg['zero_latency'], t_first=T1,
              t_last=ticks - 1, on_tick=on_tick, rule_g=cfg['rule_g'], hook=ver, region_budget=CONFIG['region_budget_s'])
    life = None if horizon is None else dict(positions=tr.positions, r=tr.r, horizon=horizon)
    options = arm_options(arm)
    restart_log = []
    T_run = budget(arm, row)  # read once, so the file read is not charged to each timed restart
    def restart(a, xy, t):
        out = R0m.start(a, xy, L, U, H, N, f'{uid}-t{t}', NAMESPACE, dict(start_caps(N), T=T_run))
        info = out['info']
        restart_log.append(dict(t=t, status=info['status'], blocks=[dict(T_b=x['T_b'], tree_calls=x['search']['tree_calls'], stop=x['search']['stop']) for x in info.get('per_block', []) if 'search' in x]))
        return out
    if arm in R_ARMS:
        res, calls, tks = MQ44.run_q44(tr.adjacency, lambda t: tr.positions[t], N, groups, heads,
                                      unit_seed(uid), restart=restart, **options, **kw)
    else:
        res, calls, tks = MQR.run_q47(tr.adjacency, lambda t: tr.positions[t], N, groups, heads,
                                     unit_seed(uid), life=life, restart=restart, **options, **kw)
    recorded_calls(arm, calls)
    if arm not in R_ARMS:
        assert all(c['delay'] == max(1, math.ceil(cfg['w_scale'] * c['v_s'])) for c in calls)
    compact_calls(calls)
    d = Path(outdir) / uid / name; d.mkdir(parents=True, exist_ok=True)
    rows = rec.rows; assert rows[0]['t'] == T1 and len(rows) == ticks - T1
    summ = summary_of(rec, ex, L)
    void = st.report()
    jdump(d / 'result.json', dict(unit=uid, run=run, arm=arm, mode=mode, rep=rep, clock='wall', trace=row['id'], N=N,
                                  mobility=row['mobility'], motion=row['motion'], family=row['family'], d=row['target_degree'], L=L, U=U, H=H,
                                  gamma=gamma_of(row), seed=unit_seed(uid), excluded=excluded(row), horizon=horizon, t_first=T1, t_last=ticks - 1, arm_parameters=resolved_parameters(arm), summary=summ,
                                  controller=res, trace_sha256=row['sha256'],
                                  start=dict(arm=start_arm, partition_sha256=sinfo['partition_sha256'], cpu_s=sinfo['cpu_s'], life=sinfo['life']),
                                  q12_constants=None, q12_constants_sha256=None,
                                  **(dict(T_budget=budget(arm, row)) if arm in R_ARMS else dict(w_scale=cfg['w_scale'], zero_latency=cfg['zero_latency'])),
                                  controller_sha256=sha(HERE / ('multisite_q44.py' if arm in R_ARMS else 'multisite_q47w.py')), **file_shas(),
                                  cpus=[the_cpu] if the_cpu is not None else None, void=void, peak_rss_mb=peak_rss_mb(),
                                  started_at=started_at, unit_cpu_s=time.process_time() - c_unit, wall_s=time.perf_counter() - w0, host=HOST, finished=now()))
    if arm in R_ARMS: jdump(d / 'restart_log.json.gz', restart_log, gz=True)
    jdump(d / 'calls.json.gz', calls, gz=True)
    jdump(d / 'ticks.json.gz', dict(scene=scene, rows=rec.rows, controller=tks, cpu_per_tick=cpu_t, steal=st.rows if st else None), gz=True)
    T.save_npz(d / 'archive.npz', dict(rec.archive(), excluded_13_15=np.packbits(ex, axis=1)),
               dict(unit=uid, run=name, note='rows 0..T-1, tick 0 empty (runs start at tick 1); served/served2/excluded packed along UAVs (np.unpackbits(..., axis=1, count=N)); cid/head -1 = none'))
    verification = dict(rule_g=ver.report(), calls=QC.check_calls(calls, cfg['zero_latency']))
    assert not verification['rule_g']['violations'] and verification['calls']['passed']
    if arm in TRIGGER_ARMS:
        from checks.trigger_check import check_queue
        verification['C7'] = check_queue(res, calls, tks)
    jdump(d / 'verify.json', verification)
    (d / 'committed.json').write_text(json.dumps(dict(unit=uid, run=run, rep=rep, finished=now())), encoding='utf-8')
    print(uid, name, 'COMMITTED', flush=True)


def summary_of(rec, ex, L):
    """metrics.Recorder.summary over ticks 1..300 (its rows hold only those ticks) plus windowed served shares."""
    s = rec.summary(None)
    if L == 8:                                                     # (8,12,3): 13-15 deduction on ticks 1..300 only
        keep = ~ex[T1:]; Sx = int((rec.served[T1:] & keep).sum()); Cx = sum(r['cap_ex'] for r in rec.rows)
        s.update(A_node_ex=Sx / max(int(keep.sum()), 1), ratio_cap_ex=Sx / Cx if Cx else None, excluded_uav_ticks=int(ex[T1:].sum()))
    n = rec.n
    for w in (10, 30, 100):
        s[f'A_node_w{w}'] = float(rec.served[T1:T1 + w].sum()) / (n * w)
    return s


def run_rival(uid, run, outdir, rep, cpu, t_last):
    arm = run[:-1]
    assert arm in RIVALS and run[-1] == 'W'
    the_cpu = wall_guard(cpu); c0 = time.process_time(); w0 = time.perf_counter(); started_at = time.time()
    if arm == 'V': check_selection(outdir, started_at)
    row, L, U, H = parse_unit(uid); tr = load_trace(row)
    if t_last is not None: tr.positions = tr.positions[:t_last + 1]
    obj = make_arms(dict(unit=uid, N=row['N'], L=L, U=U, H=H), [arm])[arm]
    scenes, ex = scene_of(tr, L, U, H); st = StealTicks(the_cpu)
    rec, steps, init, busy, outside = arm_loop(obj, tr, L, U, H, 'W', scenes, ex, st.tick)
    ev = collections.Counter()
    for step in steps: ev.update(step['ev'])
    summ = summary_of(rec, ex, L); assert summ['why']['large'] == 0
    summ['M'] = sum(r['changed'] for r in rec.rows[1:])
    controller = dict(**timing_of(steps), init=init, busy_ticks=busy, ev=dict(ev), head_outside_cluster_ticks=outside, M=summ['M'])
    d = Path(outdir) / uid / run_dir_name(run, rep); d.mkdir(parents=True, exist_ok=True)
    jdump(d / 'result.json', dict(unit=uid, run=run, arm=arm, mode='W', rep=rep, clock='wall', trace=row['id'], N=row['N'],
        mobility=row['mobility'], motion=row['motion'], family=row['family'], d=row['target_degree'], L=L, U=U, H=H,
        excluded=excluded(row), t_first=T1, t_last=len(tr.positions)-1, arm_parameters=resolved_parameters(arm),
        summary=summ, controller=controller, trace_sha256=row['sha256'],
        start=None,
        q12_constants=None, q12_constants_sha256=None, vmasc_params=resolved_parameters(arm)['params'], controller_sha256=sha(HERE / 'vmasc.py'), **file_shas(),
        cpus=[the_cpu], void=st.report(), peak_rss_mb=peak_rss_mb(), unit_cpu_s=time.process_time()-c0,
        started_at=started_at, wall_s=time.perf_counter()-w0, host=HOST, finished=now()))
    jdump(d / 'calls.json.gz', steps, gz=True)
    jdump(d / 'ticks.json.gz', dict(scene=scenes[1:], rows=rec.rows, controller=[], steal=st.rows), gz=True)
    T.save_npz(d / 'archive.npz', dict(rec.archive(), excluded_13_15=np.packbits(ex, axis=1)),
               dict(unit=uid, run=run_dir_name(run, rep), note='Q45 O1 records, Q50 unprefixed Recorder archive keys'))
    jdump(d / 'committed.json', dict(unit=uid, run=run, rep=rep, finished=now()))
    print(uid, run_dir_name(run, rep), 'COMMITTED', flush=True)


def member_sets(cid):
    return sorted(tuple(int(v) for v in np.flatnonzero(cid == k)) for k in sorted(set(cid)) if k >= 0)


# ---------------------------------------------------------------------------------------------- checks and trial table
def compare(outdir, ra, rb, only=None):
    """C4: VMaSC repetitions, excluding wall/CPU measurements only."""
    raw = Path(outdir); us = CONFIG['groups']['check'] if only is None else only; bad = []
    for u in us:
        A, B = raw/u/ra, raw/u/rb
        with np.load(A/'archive.npz') as za, np.load(B/'archive.npz') as zb:
            for key in ('served','served2','cid','head','excluded_13_15'):
                if not np.array_equal(za[key],zb[key]): bad.append((u,'archive',key))
        a,b = jload(A/'result.json'),jload(B/'result.json')
        assert a['arm'] == b['arm'] and a['arm'] in RIVALS
        for key in ('summary','arm_parameters','start'):
            if a[key] != b[key]: bad.append((u,key))
        for key in ('steps','busy_ticks','ev','head_outside_cluster_ticks','M','delay_ge2_steps','delay_ge2_share','delay_max','delay_counts'):
            if a['controller'][key] != b['controller'][key]: bad.append((u,'controller',key))
        ca,cb = jload(A/'calls.json.gz'),jload(B/'calls.json.gz')
        clean = lambda xs: [{k:v for k,v in x.items() if k not in ('v_s','cpu_s')} for x in xs]
        if clean(ca) != clean(cb): bad.append((u,'calls'))
        ta,tb = jload(A/'ticks.json.gz'),jload(B/'ticks.json.gz')
        for key in ('scene','rows'):
            if ta[key] != tb[key]: bad.append((u,'ticks',key))
    print('C4',not bad,'units',len(us),'differences',len(bad))
    log(f'C4 {raw.name} {ra} {rb}: units={len(us)}, differences={len(bad)}')
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*')
    ap.add_argument('--units', default=''); ap.add_argument('--rep', type=int)
    ap.add_argument('--cpu', type=int); ap.add_argument('--t-last', type=int)
    a = ap.parse_args(); only = [u for u in a.units.split(',') if u]
    if a.cmd == 'run': run_one(a.args[0], a.args[1], a.args[2], a.rep, a.cpu, a.t_last)
    elif a.cmd == 'probe': probe(a.cpu)
    elif a.cmd == 'compare':
        if compare(a.args[0], a.args[1], a.args[2], only or None): raise SystemExit(1)
    else: raise SystemExit('unknown command ' + a.cmd)


if __name__ == '__main__': main()

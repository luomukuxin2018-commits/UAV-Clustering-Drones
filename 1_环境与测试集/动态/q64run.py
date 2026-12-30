"""Q64 new test batch W runner. Frozen controllers, one shared GL start per unit."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
import argparse, collections, hashlib, json, math, sys, time, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent / '数据'   # [整理] 原为 HERE.parent
sys.path.insert(0, str(HERE.parents[1])); import layout; layout.use('dynamic')   # [整理] 原为把 HERE、ROOT 放进 sys.path
import traces as T
from bhcm.maintenance2 import Checker
import metrics as X
import r0 as R0m
import multisite_q47w as MQR
import multisite_q47 as MQ0
import multisite_q44 as MQS
import multisite_q44p as MQP
import lifelib as LL
from vmasc import VMaSC
import methods as M
import samestart as SS
from localrule import LocalRule
from bhcm.metrics import migration
import q38check as QC
from bhcm.det.clock import Clock

from q41lib import (CONFIG, NAMESPACE, MANIFEST, manifest_sha, HOST, now, sha, jdump, jload, parse_unit, load_trace,
                    start_caps, unit_seed, gamma_of, excluded, partition_file)

T1 = CONFIG['t_first']
RUN_ARMS = tuple(CONFIG['arms'])
RIVALS = ('O1','O2','O3','V','O1s','O2s','O3s','Vs','LRc')
OWN = ('O1','O2','O3','V')
R_ARMS = ('Rf64','Rp10','Rp30')
MODES = 'W'
SRV = CONFIG['server']


def run_dir_name(run, rep):
    return f'{run}_r{rep}'


def pin(cpu):
    os.sched_setaffinity(0, {cpu})
    return sorted(os.sched_getaffinity(0))


def wall_guard(cpu):
    pin(cpu)
    return cpu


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
    return s >= SRV['steal_min_s'] - 1e-12 and 100. * s / d_wall > SRV['steal_pct_max']


class StealTicks:
    """Per-tick wall seconds and steal counts of the pinned CPU, read in the tick callback (outside every call window)."""

    def __init__(self, cpu):
        self.cpu = cpu; self.read = lambda: Path('/proc/stat').read_text()
        self.clk_tck = os.sysconf('SC_CLK_TCK')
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
    ops = {}
    for op, _size, n, s, ss in rec['ops']:
        o = ops.setdefault(op, [0, 0., 0.]); o[0] += int(n); o[1] += float(s); o[2] += float(ss)
    return dict(wall_window_s=rec['wall_window_s'], ops=ops, hits=dict(rec['hits']), milps=list(rec['milps']))


def compact_calls(calls):
    for c in calls:
        c['clock'] = compact_clock(c['clock']); c['milp_v'] = None
    return calls


def check_manifest():
    assert sha(MANIFEST) == manifest_sha()


def file_shas():
    return dict(q64run_sha256=sha(HERE / 'q64run.py'), lifelib_sha256=sha(layout.find('lifelib.py')),
                config_sha256=sha(HERE / 'config.json'), manifest_sha256=sha(MANIFEST),
                upload_manifest_sha256=sha(HERE / 'upload_manifest.json') if (HERE / 'upload_manifest.json').is_file() else None)   # [整理] 原为 lifelib 在 HERE、上传清单必有


def arm_options(arm):
    c=CONFIG['arms'][arm]
    if arm=='Rf64': return dict(reelect_now=c['reelect_now'])
    if arm.startswith('Rp'): return dict(reelect_now=c['reelect_now'],period=c['period'])
    out=dict(reelect_now=c['reelect_now'],skip_cached=c['skip_cached'],
             trig=None if arm=='R0' else dict(CONFIG['trig_rebuild']))
    if arm!='R0': out['w_scale']=c['w_scale']
    return out


def resolved_parameters(arm):
    c=dict(CONFIG['arms'][arm])
    if arm in ('TR','TRrs','R0'): c['trig']=arm_options(arm)['trig']
    return c


# ---------------------------------------------------------------------------------------------- start
def run_start(uid, outdir, arm, cpu=None):
    check_manifest()
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    aff = pin(cpu) if cpu is not None else None
    c0 = time.process_time(); w0 = time.perf_counter(); row, L, U, H = parse_unit(uid); tr = load_trace(row)
    caps = start_caps(row['N']); a1, xy1 = tr.adjacency(T1), tr.positions[T1]
    hz = CONFIG['horizon']
    ell = LL.lifetimes(tr.positions, T1, tr.r, a1, hz)
    groups, heads, life, _ = LL.start_life(a1, xy1, ell, L, U, H, row['N'], uid, NAMESPACE, caps, hz)
    groups = [sorted(int(v) for v in g) for g in groups]; heads = [int(h) for h in heads]; info = life.pop('start')
    life['horizon'] = hz
    chk = Checker(a1, L, U, H)
    assert all(chk.head_ok(g, h) for g, h in zip(groups, heads))
    d = Path(outdir) / uid / f'start_{arm}'; d.mkdir(parents=True, exist_ok=True)
    partition_file(d / 'partition.json', groups, heads)
    jdump(d / 'start.json', dict(unit=uid, arm=arm, t=T1, caps=dict(caps, m=None if caps['m'] == math.inf else caps['m']), info=info, life=life,
                                 K=len(groups), clustered=sum(map(len, groups)), N=row['N'], partition_sha256=sha(d / 'partition.json'),
                                 trace_sha256=row['sha256'], cpu_s=time.process_time() - c0, wall_s=time.perf_counter() - w0, cpus=aff,
                                 host=HOST, finished=now()))
    (d / 'start.committed').write_text(now(), encoding='utf-8')
    print('START_OK', flush=True)


def load_start(uid, outdir, arm):
    d = Path(outdir) / uid / f'start_{arm}'; p = jload(d / 'partition.json'); s = jload(d / 'start.json')
    assert sha(d / 'partition.json') == s['partition_sha256']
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
    return dict(A1=c['A1'], A2=c['A2'], T=c['T_ref'][str(N)], m=c['m'])


def probe_unit(uid):
    tid, cons = uid.rsplit('-L', 1); L, rest = cons.split('U'); U, H = rest.split('H')
    rows = jload(ROOT / 'Q41_链路寿命维护检验_开发集' / 'traces_manifest_dev.json')['rows']
    row = next(r for r in rows if r['id'] == tid)
    return row, int(L), int(U), int(H)


# ---------------------------------------------------------------------------------------------- one run


def run_one(uid, run, outdir, rep=None, cpu=None, t_last=None):
    check_manifest()
    if run[:-1] in RIVALS: return run_rival(uid,run,outdir,rep,cpu,t_last)
    warnings.filterwarnings('ignore', message='Unrecognized options detected')
    arm, mode = run[:-1], run[-1]
    name = run_dir_name(run, rep)
    the_cpu = wall_guard(cpu)
    c_unit = time.process_time(); w0 = time.perf_counter(); started_at = time.time()
    cfg = CONFIG['arms'][arm]; start_arm = cfg['start']
    horizon = None if arm in R_ARMS else cfg['horizon']
    row, L, U, H = parse_unit(uid)
    tr = load_trace(row); N = tr.N; ticks = tr.positions.shape[0] if t_last is None else t_last + 1
    groups, heads, sinfo = load_start(uid, outdir, start_arm)
    rec = X.Recorder(N, L, U, H, ticks); scene = []; ex = np.zeros((ticks, N), bool); cpu_t = []; state = dict(prev=None, c=time.process_time())
    st = StealTicks(the_cpu)
    def on_tick(t, a, chk, clusters):
        st.tick(t)
        xy = tr.positions[t]; d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1); inr = d2 <= tr.r * tr.r; np.fill_diagonal(inr, False)
        sc, exm = X.scene(a, state['prev'], inr, L, U, H); state['prev'] = inr; sc['t'] = t; scene.append(sc); ex[t] = exm
        rec.add(t, chk, clusters, sc['cap'], sc['cap_ex'])
        c = time.process_time(); cpu_t.append(round(c - state['c'], 5)); state['c'] = c
    ver = QC.Verifier(L, U, H)
    clk = Clock('measure')
    kw = dict(L=L, U=U, H=H, gamma=gamma_of(row), clk=clk, repair=CONFIG['arms'][arm]['repair'], zero_latency=False, t_first=T1,
              t_last=ticks - 1, on_tick=on_tick, rule_g=cfg['rule_g'], hook=ver, region_budget=cfg['region_budget'] if arm=='TRrs' else CONFIG['region_budget_s'])
    life = None if horizon is None else dict(positions=tr.positions, r=tr.r, horizon=horizon)
    options = arm_options(arm)
    restart_log = []
    T_run = cfg['T'][str(N)] if arm in R_ARMS or arm=='TRrs' else start_caps(N)['T']
    def restart(a, xy, t):
        out = R0m.start(a, xy, L, U, H, N, f'{uid}-t{t}', NAMESPACE, dict(start_caps(N), T=T_run))
        info = out['info']
        restart_log.append(dict(t=t, status=info['status'], blocks=[dict(T_b=x['T_b'], tree_calls=x['search']['tree_calls'], stop=x['search']['stop']) for x in ([] if info['status'] == 'no_block' else info['per_block']) if x['k'] > 1 and x['status'] == 'ok']))
        return out
    if arm in R_ARMS:
        controller = MQS if arm == 'Rf64' else MQP
        res, calls, tks = controller.run_q44(tr.adjacency, lambda t: tr.positions[t], N, groups, heads,
                                      unit_seed(uid), restart=restart, **options, **kw)
    else:
        controller = MQ0 if arm=='R0' else MQR
        res, calls, tks = controller.run_q47(tr.adjacency, lambda t: tr.positions[t], N, groups, heads,
                                     unit_seed(uid), life=life, restart=restart, **options, **kw)
    if arm in R_ARMS:
        for call in calls: call['cancelled_at']=None
    scale = 1
    assert all(c['delay']==max(1,math.ceil(c['v_s'])) for c in calls)
    if arm in R_ARMS:
        assert all(b['t_launch'] >= a['t_release'] for a, b in zip(calls, calls[1:]))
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
                                  T_budget=T_run, w_scale=scale, zero_latency=False,
                                  controller_sha256=sha(Path(controller.__file__)), **file_shas(),
                                  cpus=[the_cpu], void=void, peak_rss_mb=peak_rss_mb(),
                                  started_at=started_at, unit_cpu_s=time.process_time() - c_unit, wall_s=time.perf_counter() - w0, host=HOST, finished=now()))
    jdump(d / 'restart_log.json.gz', restart_log, gz=True)
    jdump(d / 'calls.json.gz', calls, gz=True)
    jdump(d / 'ticks.json.gz', dict(scene=scene, rows=rec.rows, controller=tks, cpu_per_tick=cpu_t, steal=st.rows), gz=True)
    T.save_npz(d / 'archive.npz', dict(rec.archive(), excluded_13_15=np.packbits(ex, axis=1)),
               dict(unit=uid, run=name, note='rows 0..T-1, tick 0 empty (runs start at tick 1); served/served2/excluded packed along UAVs (np.unpackbits(..., axis=1, count=N)); cid/head -1 = none'))
    verification = dict(rule_g=ver.report(), calls=QC.check_calls(calls, False))
    assert not verification['rule_g']['violations'] and verification['calls']['passed']
    if arm in ('TR','TRrs'):
        from checks.trigger_check import check_queue
        verification['C4'] = check_queue(res, calls, tks)
    jdump(d / 'verify.json', verification)
    (d / 'committed.json').write_text(json.dumps(dict(unit=uid, run=run, rep=rep, finished=now())), encoding='utf-8')
    print('COMMITTED',flush=True)


def summary_of(rec, ex, L):
    return rec.summary(None)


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


def timing_of(steps):
    v = [s['v_s'] for s in steps]; d = [s['delay'] for s in steps]
    return dict(steps=len(steps), v_median_ms=1000*float(np.median(v)), v_mean_ms=1000*float(np.mean(v)),
                v_p99_ms=1000*float(np.quantile(v, .99)), v_max_ms=1000*max(v), T=sum(v),
                compute_share=sum(v)/300, delay_ge2_steps=sum(x >= 2 for x in d),
                delay_ge2_share=sum(x >= 2 for x in d)/len(d), delay_max=max(d),
                delay_counts=dict(collections.Counter(d)))




def make_arms(meta, name):
    n,l,u,h=(meta[k] for k in ('N','L','U','H')); cfg=CONFIG['arms'][name]
    if name=='LRc': return LocalRule(cfg['version'])
    if name=='Vs': return SS.VMaSC(l,u,h,**cfg['params'])
    if name=='V': return VMaSC(l,u,h,**cfg['params'])
    module=M if name in OWN else SS
    common=dict(aligned=cfg['aligned'],maintain=cfg['maintain'],**cfg['params'])
    if name in ('O1','O1s'): return module.DSWCA(l,u,**common)
    if name in ('O2','O2s'):
        seed=R0m.seed_of(NAMESPACE,meta['unit'],'CWCA')
        return module.CWCA(l,u,round(2*n/(l+u)),seed,**common)
    return module.FWCA(l,u,n,**common)


def deployment(clusters, n):
    groups = [list(g) for g, _ in clusters]
    assigned = set().union(*(set(g) for g in groups))
    return groups + [[v] for v in range(n) if v not in assigned]


def arm_loop(arm, tr, L, U, H, groups, heads, scenes, tick_callback):
    """Q55 W loop, with an untimed external start on the tick-1 graph."""
    ticks = len(tr.positions)
    arm.init_from(groups, heads, context(tr, T1, L, U, H))
    installed = [(list(g), h) for g, h in zip(groups, heads)]
    rec = X.Recorder(tr.N, L, U, H, ticks)
    pending = None
    steps = []
    busy = total_migration = 0
    for t in range(T1, ticks):
        if pending is not None and pending[0] <= t:
            total_migration += migration(deployment(installed, tr.N), deployment(pending[1], tr.N), tr.N)
            installed = pending[1]
            pending = None
        chk = Checker(tr.adjacency(t), L, U, H)
        sc = scenes[t]
        rec.add(t, chk, installed, sc['cap'], sc['cap_ex'])
        if t < ticks - 1:
            if pending is None:
                v, cpu = step_time(arm, context(tr, t, L, U, H))
                delay = max(1, math.ceil(v))
                pending = (t + delay, snapshot(arm))
                steps.append(dict(t=t, v_s=v, cpu_s=cpu, delay=delay, ev=dict(arm.ev)))
            else:
                busy += 1
        tick_callback(t)
    return rec, steps, busy, total_migration


def init_time(arm, ctx):
    c0 = time.process_time(); w0 = time.perf_counter()
    arm.init(ctx)
    return time.perf_counter() - w0, time.process_time() - c0


def own_loop(arm, tr, L, U, H, scenes, tick_callback):
    ticks = len(tr.positions); rec = X.Recorder(tr.N, L, U, H, ticks)
    w_init, c_init = init_time(arm, context(tr, 0, L, U, H))
    installed = snapshot(arm); pending = None; steps = []; busy = 0; outside = 0; moved = 0
    s, s2, cid, head, _ = X.tick(Checker(tr.adjacency(0), L, U, H), tr.N, L, U, installed)
    rec.served[0], rec.served2[0], rec.cid[0], rec.head[0] = s, s2, cid, head
    for t in range(1, ticks):
        if pending is not None and pending[0] <= t:
            moved += migration(deployment(installed,tr.N),deployment(pending[1],tr.N),tr.N)
            installed = pending[1]; pending = None
        chk = Checker(tr.adjacency(t), L, U, H)
        sc = scenes[t]; outside += sum(h not in g for g, h in installed)
        rec.add(t, chk, installed, sc['cap'], sc['cap_ex'])
        if t < ticks - 1:
            if pending is None:
                v, cpu = step_time(arm, context(tr, t, L, U, H))
                delay = max(1, math.ceil(v))
                pending = (t + delay, snapshot(arm))
                steps.append(dict(t=t, v_s=v, cpu_s=cpu, delay=delay, ev=dict(arm.ev)))
            else:
                busy += 1
        tick_callback(t)
    return rec, steps, dict(wall_s=w_init, cpu_s=c_init), busy, outside, moved


def run_rival(uid, run, outdir, rep, cpu, t_last):
    arm = run[:-1]
    the_cpu = wall_guard(cpu)
    c0 = time.process_time(); w0 = time.perf_counter(); started_at = time.time()
    row, L, U, H = parse_unit(uid)
    tr = load_trace(row)
    if t_last is not None:
        tr.positions = tr.positions[:t_last + 1]
    obj = make_arms(dict(unit=uid, N=row['N'], L=L, U=U, H=H), arm)
    scenes, ex = scene_of(tr, L, U, H)
    st = StealTicks(the_cpu)
    if arm in OWN:
        rec,steps,init,busy,outside,moved=own_loop(obj,tr,L,U,H,scenes,st.tick)
        start=None
    else:
        groups,heads,sinfo=load_start(uid,outdir,'GL')
        rec,steps,busy,moved=arm_loop(obj,tr,L,U,H,groups,heads,scenes,st.tick)
        start=dict(arm='GL',partition_sha256=sinfo['partition_sha256'],cpu_s=sinfo['cpu_s'],life=sinfo['life'])
    ev = collections.Counter()
    for step in steps:
        ev.update(step['ev'])
    summ = summary_of(rec, ex, L)
    ctl = dict(**timing_of(steps), busy_ticks=busy, ev=dict(ev), M=moved)
    if arm in OWN: ctl.update(init=init,head_outside_cluster_ticks=outside)
    d = Path(outdir) / uid / run_dir_name(run, rep)
    controller_file = 'localrule.py' if arm=='LRc' else 'vmasc.py' if arm=='V' else 'methods.py' if arm in OWN else 'samestart.py'
    jdump(d / 'result.json', dict(unit=uid, run=run, arm=arm, mode='W', rep=rep, clock='wall',
        trace=row['id'], N=row['N'], mobility=row['mobility'], motion=row['motion'], family=row['family'],
        d=row['target_degree'], L=L, U=U, H=H, excluded=excluded(row), t_first=T1, t_last=len(tr.positions)-1,
        arm_parameters=resolved_parameters(arm), summary=summ, controller=ctl, trace_sha256=row['sha256'],
        start=start,
        q12_constants=None, q12_constants_sha256=None, controller_sha256=sha(layout.find(controller_file)),
        **file_shas(), cpus=[the_cpu], void=st.report(), peak_rss_mb=peak_rss_mb(),
        unit_cpu_s=time.process_time()-c0, started_at=started_at, wall_s=time.perf_counter()-w0,
        host=HOST, finished=now()))
    jdump(d / 'calls.json.gz', steps, gz=True)
    jdump(d / 'ticks.json.gz', dict(scene=scenes[1:], rows=rec.rows, controller=[], steal=st.rows), gz=True)
    T.save_npz(d / 'archive.npz', dict(rec.archive(), excluded_13_15=np.packbits(ex, axis=1)),
               dict(unit=uid, run=run_dir_name(run, rep), note='own start recorded at tick 0' if arm in OWN else 'tick 0 empty; common start at tick 1'))
    jdump(d / 'verify.json', dict(C2='LR step assertions passed' if arm.startswith('LR') else 'original rival records'))
    jdump(d / 'committed.json', dict(unit=uid, run=run, rep=rep, finished=now()))
    print('COMMITTED',flush=True)


# ---------------------------------------------------------------------------------------------- command line


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*')
    ap.add_argument('--rep', type=int)
    ap.add_argument('--cpu', type=int); ap.add_argument('--t-last', type=int)
    a = ap.parse_args()
    if a.cmd == 'run': run_one(a.args[0], a.args[1], a.args[2], a.rep, a.cpu, a.t_last)
    elif a.cmd == 'probe': probe(a.cpu)
    elif a.cmd == 'start': run_start(a.args[0],a.args[1],'GL',a.cpu)
    else: raise SystemExit('unknown command ' + a.cmd)


if __name__ == '__main__': main()

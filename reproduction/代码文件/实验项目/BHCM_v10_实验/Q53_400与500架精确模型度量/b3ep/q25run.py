"""Text copy from Q25_静态分簇30秒对比确认/run.py. Nodes unchanged; imports relocated."""
import contextlib
from . import q24run as Q24
from . import q23run as Q23
from . import q21run as R
from . import q20lib as q
from . import ils as S
from bhcm import baselines_partition as bp


NS_SEED = 'bhcm-q25-static-30s-20261026'


READ = (1., 5., 10., 30.)


SAVE_T = 30.


BUDGET = 30.


J2_PAPER = dict(burst_length=11, spanning_tree='random', node_repeats=1)   # b = 10 steps (Cannon et al. 2023, 4.3.2, 4.4)


@contextlib.contextmanager
def namespace(ns):
    old = R.NS_SEED; R.NS_SEED = ns
    try:
        yield
    finally:
        R.NS_SEED = old


def gseed(iid, domain):
    with namespace(NS_SEED): return R.gseed(iid, domain)


def compact(part):
    return [[int(c['head']), sorted(int(v) for v in c['members'])] for c in part]


_SNAP = {}


def _wrap_search():
    """Copy the B3E+ partition at the 30 s reading without touching the search: the start state and every new best."""
    if getattr(S.IlsArm, '_q25', False): return
    orig_nb, orig_init = S.IlsArm.note_best, Q23.W2Arm.__init__

    def note_best(self, source):
        orig_nb(self, source)
        if self.timeline[-1]['t'] <= SAVE_T: _SNAP.update(t=self.timeline[-1]['t'], J=self.J, part=compact(self.part))

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        _SNAP.clear()
        if self.timeline[0]['t'] <= SAVE_T: _SNAP.update(t=self.timeline[0]['t'], J=self.J, part=compact(self.part))
    S.IlsArm.note_best = note_best; Q23.W2Arm.__init__ = init; S.IlsArm._q25 = True


def saved_from_snap(a, row, reading):
    """The copied B3E+ state at 30 s, checked against the 30 s reading (same J)."""
    if not reading['legal']: return dict(t_read=SAVE_T, legal=False)
    assert _SNAP and _SNAP['J'] == reading['J'], (row['id'], _SNAP.get('J'), reading['J'])
    part = [dict(members=m, head=h) for h, m in _SNAP['part']]; m = R.metrics(a, part, row)
    assert m['legal'] and m['J'] == reading['J'] and m['K'] == reading['K'], (row['id'], m)
    return dict(t_read=SAVE_T, legal=True, K=m['K'], J=m['J'], t_state=_SNAP['t'], clusters=_SNAP['part'])


def arm_b3ep(data, row):
    _wrap_search(); _SNAP.clear()
    out = Q24.arm_b3ep(data, row)
    r30 = next(x for x in out['readings'] if x['t_read'] == SAVE_T)
    out['saved30'] = saved_from_snap(data['adjacency'], row, r30)
    return out


def native(a, row, legal_rec, misses):
    """Q21 run.reading's native part (no S1)."""
    if legal_rec is not None:
        part = bp.to_validation(legal_rec); nat = R.metrics(a, part, row); assert nat['legal'] and nat['J'] == legal_rec['J'], row['id']
        nat.update(t=legal_rec['t'], source=legal_rec['source'])
        return nat, part
    nat = dict(legal=False, K=None, J=None, hbar=None, n_misses=len(misses))
    if misses: nat.update(miss_K=misses[0]['K'], miss_bad=misses[0]['bad'], miss_source=misses[0]['source'])
    return nat, None


def arm_opp(data, row, name, prm, seed, budget=BUDGET, read_at=None):
    """Q21 run.arm_opponent with the given parameters and seed, native readings only, the 30 s partition kept."""
    method = 'J2' if name == 'J2q21' else name
    if read_at is None: read_at = (BUDGET,) if method in bp.BUDGET_AWARE else READ
    prm = R.resolve(prm, row); bp.reset_work(); prob = R.problem(data, row); c0 = q.cpu()
    r = bp.METHODS[method](prob, prm, seed, budget); used = q.cpu() - c0; tr = r.track; a = data['adjacency']
    out = dict(arm=name, method=method, budget=budget, params=prm, seed=seed, cpu_s=used, stats=r.stats, work=dict(bp.WORK),
               timeline=tr.summary(), readings=[])
    for t in read_at:                      # [Q21 D20] only states reached by CPU time t count
        kind, rec = tr.at(t); lg = rec if kind == 'legal' else None; ms = R.misses_of(tr, t) if lg is None else []
        nat, part = native(a, row, lg, ms); out['readings'].append(dict(t_read=t, native=nat))
        if t == SAVE_T:
            out['saved30'] = dict(t_read=t, legal=False) if part is None else dict(t_read=t, legal=True, K=nat['K'], J=nat['J'], t_state=nat['t'], clusters=compact(part))
    return out

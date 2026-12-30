"""Text copy from Q23_两个弱点改进_开发集/run.py. Nodes unchanged; imports relocated."""
import hashlib, json, math
import numpy as np
from . import step5 as S5
from . import step3 as S3
from . import ils as S
from . import c2_pairs as C2
from . import q22run as Q22
from . import q21run as R
from . import q20lib as q
from . import q14lib as lib
import contextlib
from bhcm import baselines_partition as bp
from . import c1 as C1


N = 400


READ = (1., 5., 10., 30.)


BUDGET = 30.


BIG = 24                     # W2 rules only for merged pairs with more UAVs than this


W1C_TREES = 30


W1B_ATTEMPTS = 160


def as_partition(nb, parts, H):
    out = []
    for m in parts:
        c = lib.center(nb, sorted(m), H)
        if c is None: return None
        out.append(dict(members=sorted(m), head=c[1]))
    return out


def fallback_j2init(data, row, left):
    """W1a: J2's initial partition with a CPU budget `left`."""
    prob = R.problem(data, row); j = bp.J2(prob, Q22.j2_params(row), R.mseed(row, 'W1a'), left)
    parts = j.initial()
    return parts, dict(init_tries=j.stats['init_tries'])


def _own_split(nb, m, k, L, U, H, rng):
    if k == 1: return [m] if lib.center(nb, sorted(m), H) is not None else None
    if k == 2:
        b = C2.tree_best(nb, m, L, U, H, W1C_TREES, rng)
        return None if b is None else [b[1], b[2]]
    n = len(m); kl = k // 2; kr = k - kl; lo = max(kl * L, n - kr * U); hi = min(kl * U, n - kr * L)
    if lo > hi: return None
    idx = {v: i for i, v in enumerate(m)}; edges = [(idx[u], idx[w]) for u in m for w in nb[u] if w in idx and idx[u] < idx[w]]
    target = n * kl / k; best = None
    for _ in range(W1C_TREES):
        tree = C2.random_tree(n, edges, rng); order = [0]; par = {0: -1}
        for v in order:
            for w in tree[v]:
                if w not in par: par[w] = v; order.append(w)
        if len(order) < n: return None
        size = [1] * n
        for v in reversed(order[1:]): size[par[v]] += size[v]
        for v in order[1:]:
            for s, below in ((size[v], True), (n - size[v], False)):
                if lo <= s <= hi and (best is None or abs(s - target) < best[0]): best = (abs(s - target), tree, par, v, below)
        if best is not None and best[0] < .5: break
    if best is None: return None
    _, tree, par, v, below = best; side = set(); st = [v]
    while st:
        x = st.pop(); side.add(x); st += [w for w in tree[x] if w != par[x] and w not in side]
    A_ = [m[i] for i in range(n) if (i in side) == below]; B_ = [m[i] for i in range(n) if (i in side) != below]
    left = _own_split(nb, A_, kl, L, U, H, rng)
    if left is None: return None
    right = _own_split(nb, B_, kr, L, U, H, rng)
    return None if right is None else left + right


def fallback_own(data, row, left):
    """W1c: own recursive split per connected component, restarted until legal or CPU `left` is used."""
    c0 = q.cpu(); nb = lib.neighbours(data['adjacency']); prob = R.problem(data, row); rng = np.random.default_rng(R.mseed(row, 'W1c'))
    alloc = prob.component_counts() if len(prob.components) > 1 else [(list(range(N)), row['Kstar'])]
    if alloc is None: return None, dict(tries=0)
    done = []; tries = 0
    for members, k in alloc:
        while True:
            if q.cpu() - c0 >= left: return None, dict(tries=tries)
            tries += 1; parts = _own_split(nb, list(members), k, row['L'], row['U'], row['H'], rng)
            if parts is not None: done += parts; break
    return done, dict(tries=tries)


@contextlib.contextmanager
def attempts(n):
    old = C1.alg1_a4.A4_ATTEMPTS[N]; C1.alg1_a4.A4_ATTEMPTS[N] = n
    try:
        yield
    finally:
        C1.alg1_a4.A4_ATTEMPTS[N] = old


def start(data, row, kind):
    """kind = B3E (Q22 start), W1a, W1c, W1b. dict(partition, final, cpu_s, first, fallback)."""
    c0 = q.cpu()
    if kind == 'W1b':
        with attempts(W1B_ATTEMPTS): sp = S5.c1_start(data, row)
    else:
        sp = S5.c1_start(data, row)
    fb = None
    if not sp['final']['legal'] and kind in ('W1a', 'W1c'):
        f0 = q.cpu(); left = BUDGET - (f0 - c0)
        parts, info = (fallback_j2init if kind == 'W1a' else fallback_own)(data, row, left)
        part = None if parts is None else as_partition(lib.neighbours(data['adjacency']), parts, row['H'])
        m = R.metrics(data['adjacency'], part, row)
        fb = dict(info, legal=m['legal'], K=m['K'], hbar_raw=m.get('hbar'), cpu_s=q.cpu() - f0)
        if m['legal']:
            part = R.s1_polish(data, row, part, m['J'])['partition']
            sp = dict(sp, partition=part, final=R.metrics(data['adjacency'], part, row))
    return dict(sp, cpu_s=q.cpu() - c0, fallback=fb)


def tree_best_pruned(nb, members, L, U, H, T, rng):
    """c2_pairs.tree_best with pruning (W2-1): same random trees, same chosen cut; side B is skipped when
    hop(A) + |B| - 1 >= best so far, both sides when |A| + |B| - 2 >= best."""
    m = list(members); idx = {v: i for i, v in enumerate(m)}; n = len(m)
    edges = [(idx[u], idx[w]) for u in m for w in nb[u] if w in idx and idx[u] < idx[w]]
    best = None; memo = {}
    for _ in range(T):
        tree = C2.random_tree(n, edges, rng); root = 0; order = [root]; par = {root: -1}
        for v in order:
            for w in tree[v]:
                if w not in par: par[w] = v; order.append(w)
        size = [1] * n
        for v in reversed(order[1:]): size[par[v]] += size[v]
        for v in order[1:]:
            if not (L <= size[v] <= U and L <= n - size[v] <= U): continue
            if best is not None and n - 2 >= best[0]: continue
            side = set(); st = [v]
            while st:
                x = st.pop(); side.add(x); st += [w for w in tree[x] if w != par[x] and w not in side]
            key = frozenset(side)
            if key in memo:
                r = memo[key]
            else:
                A_ = sorted(m[i] for i in side); B_ = sorted(m[i] for i in range(n) if i not in side)
                ca = lib.center(nb, A_, H)
                if ca is None: r = memo[key] = None
                elif best is not None and ca[0] + len(B_) - 1 >= best[0]: r = None    # cannot beat best now or later
                else:
                    cb = lib.center(nb, B_, H); r = memo[key] = None if cb is None else (ca[0] + cb[0], A_, B_)
            if r is not None and (best is None or r[0] < best[0]): best = r
    return best


class _Tried:
    """tried pair sets: pairs <= BIG shared by both W2-3 phases, pairs > BIG per phase."""
    def __init__(self, arm): self.arm = arm; self.small = set(); self.big = {5: set(), 30: set()}
    def _s(self, key): return self.small if len(key) <= BIG else self.big[self.arm.phase]
    def __contains__(self, key): return key in self._s(key)
    def add(self, key): self._s(key).add(key)


class W2Arm(S3.Step3Arm):
    def __init__(self, data, row, part, J, T0, rule, rng_tree, call_cap=None, trace=None):
        super().__init__(data, row, part, J, T0, 'T3', rng_tree)
        self.rule = rule if 2 * self.U > BIG else 'base'; self.phase = 30; self.tried_tree = _Tried(self)
        self.call_cap = call_cap; self.trace = trace; self.big_calls = 0

    def capped(self):
        return self.used() >= S.CPU_CAP or (self.call_cap is not None and self.tree_calls >= self.call_cap)

    def trees(self, n):
        if n <= BIG or self.rule == 'base': return S3.TREE_T
        if self.rule == 'W2-2': return 10
        return 5 if self.phase == 5 else S3.TREE_T

    def solve(self, kind, nodes):
        T = self.trees(len(nodes)); self.tree_calls += 1; self.big_calls += len(nodes) > BIG
        b = C2.tree_best(self.nb, nodes, self.L, self.U, self.H, T, self.rng_tree)
        if self.trace is not None: self.trace.append([len(nodes), T, None if b is None else [b[0], hashlib.sha256(json.dumps(b[1]).encode()).hexdigest()[:12]]])
        return None if b is None else (b[0], [b[1], b[2]])

    def local(self):
        if self.rule != 'W2-3': return super().local()
        self.equal_left = self.K
        while True:
            ga = self.action_a(); self.phase = 5; gb = self.scan('tree')
            if not gb and not self.capped(): self.phase = 30; gb = self.scan('tree')
            if not (ga or gb) or self.capped() or self.J == self.N - self.K: break


def search(data, row, sp, rule, call_cap=None, trace=None):
    """step3.run_arm (mode T3) with step5's 3-pair shake and W2Arm; returns the step3 record fields used here."""
    m = W2Arm(data, row, sp['partition'], sp['final']['J'], sp['cpu_s'], rule, np.random.default_rng((row['seed'] + 1) % 2**32), call_cap, trace)
    m.best_J = m.J; m.best = [dict(members=list(c['members']), head=c['head']) for c in m.part]
    rng = np.random.default_rng(row['seed'] % 2**32)
    m.local(); J_loc = m.best_J; t_loc = m.T0 + m.used(); shakes = 0; kept = 0; stuck = 0
    while not m.capped() and m.best_J > m.N - m.K:
        if not S5.shake(m, rng, 3, False): stuck += 1; break
        shakes += 1; m.local()
        if m.J <= m.best_J:
            kept += 1
            if m.J < m.best_J: m.note_best('shake+local')
            else: m.best = [dict(members=list(c['members']), head=c['head']) for c in m.part]
        else:
            m.part = [dict(members=list(c['members']), head=c['head']) for c in m.best]; m.J = m.best_J
    fin = R.metrics(data['adjacency'], m.best, row)
    assert fin['legal'] and fin['K'] == m.K and fin['J'] == m.best_J <= J_loc <= sp['final']['J']
    return dict(final=fin, best=m.best, hbar_local=J_loc / (m.N - m.K), t_local=t_loc, arm_cpu_s=m.used(), shakes=shakes, kept=kept,
                shake_failed=stuck, tree_calls=m.tree_calls, big_calls=m.big_calls, equal_moves=m.equal_moves, timeline=m.timeline)


def readings(rec, row):
    K = rec['final']['K']; out = []
    for t in READ:
        Js = [e['J'] for e in rec['timeline'] if e['t'] <= t]
        out.append(dict(t_read=t, legal=bool(Js), Kstar_hit=bool(Js) and K == row['Kstar'], K=K if Js else None,
                        J=min(Js) if Js else None, hbar=min(Js) / (row['N'] - K) if Js else None))
    return out

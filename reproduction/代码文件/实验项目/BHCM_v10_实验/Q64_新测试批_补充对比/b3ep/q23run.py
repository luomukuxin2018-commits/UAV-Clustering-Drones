"""Text copy from Q23_两个弱点改进_开发集/run.py (top-level nodes: BIG, W1C_TREES, as_partition, fallback_j2init, _own_split, fallback_own, start, tree_best_pruned, _Tried, W2Arm, search). Only the edits listed in EDITS.md differ."""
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
import j2_count as J2C


BIG = 24                     # W2 rules only for merged pairs with more UAVs than this


W1C_TREES = 30


def as_partition(nb, parts, H):
    out = []
    for m in parts:
        c = lib.center(nb, sorted(m), H)
        if c is None: return None
        out.append(dict(members=sorted(m), head=c[1]))
    return out


def fallback_j2init(data, row, cap):
    """W1a: J2's initial partition. [Q35 E3] count version: at most `cap` initial-partition tries in total (A1) instead of
    a CPU budget; J2Count is bp.J2 with the clock checks removed (j2_count.py)."""
    prob = R.problem(data, row); j = J2C.J2Count(prob, Q22.j2_params(row), R.mseed(row, 'W1a'), init_cap=cap)
    parts = j.initial()
    return parts, dict(init_tries=j.stats['init_tries'], capped=j.stats['init_capped'])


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


def fallback_own(data, row, cap):
    """W1c: own recursive split per connected component, restarted until legal. [Q35 E4] count version: at most `cap`
    tries in total (A2) instead of the CPU budget; the single-component case uses the graph size (Q23 had N = 400 fixed)."""
    nb = lib.neighbours(data['adjacency']); prob = R.problem(data, row); rng = np.random.default_rng(R.mseed(row, 'W1c'))
    alloc = prob.component_counts() if len(prob.components) > 1 else [(list(range(len(data['adjacency']))), row['Kstar'])]
    if alloc is None: return None, dict(tries=0, capped=False)
    done = []; tries = 0
    for members, k in alloc:
        while True:
            if tries >= cap: return None, dict(tries=tries, capped=True)
            tries += 1; parts = _own_split(nb, list(members), k, row['L'], row['U'], row['H'], rng)
            if parts is not None: done += parts; break
    return done, dict(tries=tries, capped=False)


def start(data, row, a1, a2):
    """B3E+ start (Q24 arm_b3ep uses kind 'W1a'). dict(partition, final, cpu_s, first, fallback, fallbacks).
    [Q35 E5] count version: W1a gets at most a1 J2 initial tries, and, only when W1a gives no legal partition, W1c follows
    with at most a2 tries (plan section 5 lists both; Q24/Q25 B3E+ had W1a alone, so whenever W1a succeeds the result is
    the B3E+ result). No CPU budget is read."""
    c0 = q.cpu()
    sp = S5.c1_start(data, row)
    fb = None; fbs = []
    if not sp['final']['legal']:
        for kind, fn, cap in (('W1a', fallback_j2init, a1), ('W1c', fallback_own, a2)):
            f0 = q.cpu()
            parts, info = fn(data, row, cap)
            part = None if parts is None else as_partition(lib.neighbours(data['adjacency']), parts, row['H'])
            m = R.metrics(data['adjacency'], part, row)
            fb = dict(info, kind=kind, legal=m['legal'], K=m['K'], hbar_raw=m.get('hbar'), cpu_s=q.cpu() - f0); fbs.append(fb)
            if m['legal']:
                part = R.s1_polish(data, row, part, m['J'])['partition']
                sp = dict(sp, partition=part, final=R.metrics(data['adjacency'], part, row))
                break
    return dict(sp, cpu_s=q.cpu() - c0, fallback=fbs[0] if fbs else None, fallbacks=fbs)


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
    def __init__(self, data, row, part, J, T0, rule, rng_tree, call_cap, trace=None):
        super().__init__(data, row, part, J, T0, 'T3', rng_tree)
        self.rule = rule if 2 * self.U > BIG else 'base'; self.phase = 30; self.tried_tree = _Tried(self)
        self.call_cap = call_cap; self.trace = trace; self.big_calls = 0

    def capped(self):
        """[Q35 E6] count version: stage two stops after call_cap tree re-splits (T); the CPU cap S.CPU_CAP is removed."""
        return self.tree_calls >= self.call_cap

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


def search(data, row, sp, rule, call_cap, m_cap, trace=None, arm_cls=None):
    """step3.run_arm (mode T3) with step5's 3-pair shake and W2Arm; returns the step3 record fields used here.
    [Q35 E7] count version: besides call_cap (T, in W2Arm.capped), the shake loop stops after m_cap consecutive shake
    rounds (shake + local search) without a strict improvement of the best J (new rule of plan section 5). arm_cls lets the
    unit test run the same loop with the original CPU-capped arm."""
    m = (arm_cls or W2Arm)(data, row, sp['partition'], sp['final']['J'], sp['cpu_s'], rule, np.random.default_rng((row['seed'] + 1) % 2**32), call_cap, trace)
    m.best_J = m.J; m.best = [dict(members=list(c['members']), head=c['head']) for c in m.part]
    rng = np.random.default_rng(row['seed'] % 2**32)
    m.local(); J_loc = m.best_J; t_loc = m.T0 + m.used(); shakes = 0; kept = 0; stuck = 0; no_imp = 0
    while not m.capped() and m.best_J > m.N - m.K and no_imp < m_cap:
        if not S5.shake(m, rng, 3, False): stuck += 1; break
        shakes += 1; m.local(); before = m.best_J
        if m.J <= m.best_J:
            kept += 1
            if m.J < m.best_J: m.note_best('shake+local')
            else: m.best = [dict(members=list(c['members']), head=c['head']) for c in m.part]
        else:
            m.part = [dict(members=list(c['members']), head=c['head']) for c in m.best]; m.J = m.best_J
        no_imp = 0 if m.best_J < before else no_imp + 1
    fin = R.metrics(data['adjacency'], m.best, row)
    assert fin['legal'] and fin['K'] == m.K and fin['J'] == m.best_J <= J_loc <= sp['final']['J']
    stop = ('floor' if m.best_J == m.N - m.K else 'T' if m.capped() else 'shake_failed' if stuck else 'm' if no_imp >= m_cap else 'other')
    return dict(final=fin, best=m.best, hbar_local=J_loc / (m.N - m.K), t_local=t_loc, arm_cpu_s=m.used(), shakes=shakes, kept=kept,
                shake_failed=stuck, tree_calls=m.tree_calls, big_calls=m.big_calls, equal_moves=m.equal_moves, timeline=m.timeline,
                stop=stop, no_improve_run=no_imp)

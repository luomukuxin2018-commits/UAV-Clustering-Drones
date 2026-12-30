"""Q55 VMaSC-A. Plan 2.3 V-1..V-14, arXiv:1603.05628 III-B..E.

Only the clustering state machine is implemented. The W wrapper is q55run.arm_loop.
Timers use trajectory ticks, including ticks skipped while a W result is pending.
"""
from collections import Counter
import numpy as np

HEADS = ('CH', 'ISO-CH')


class VMaSC:
    def __init__(self, L, U, H, max_ch=5, max_cm=1, merge_timer=2, small='none',
                 se_timer=2, ch_timer=2, cm_timer=2, iso_ch_timer=2):
        self.L, self.U, self.H = L, U, H  # V-6: Table V MAX_HOP := H (also H=4).
        self.max_ch = U - 1 if max_ch == 'U-1' else max_ch
        self.max_cm = U - 1 if max_cm == 'U-1' else max_cm
        self.merge_timer, self.small = merge_timer, small
        self.se_timer, self.ch_timer = se_timer, ch_timer
        self.cm_timer, self.iso_ch_timer = cm_timer, iso_ch_timer  # V-8: III-C, unspecified timer := 2.
        self.ev = Counter()

    def reset(self, n):
        self.state = ['SE'] * n
        self.parent = [-1] * n
        self.children = [set() for _ in range(n)]
        self.hop = [0] * n
        self.member = [0] * n
        self.try_connect = [set() for _ in range(n)]
        self.next_se = [0] * n
        self.born = [0] * n
        self.empty_since = [0] * n
        self.last_heard = [0] * n
        self.previous_vib = [set() for _ in range(n)]
        self.adjacent_since = {}

    @property
    def MEMBER_CH(self):
        return [self.member[i] if s in HEADS else 0 for i, s in enumerate(self.state)]

    @property
    def MEMBER_CM(self):
        return [self.member[i] if s == 'CM' else 0 for i, s in enumerate(self.state)]

    def root(self, i):
        # V-11: Algorithm 1 line 13 requires a corresponding reachable CH in the parent forest.
        while self.state[i] == 'CM' and self.parent[i] >= 0:
            i = self.parent[i]
        return i if self.state[i] in HEADS else None

    def subtree(self, i):
        out, todo = [], [i]
        while todo:
            x = todo.pop(); out.append(x); todo.extend(sorted(self.children[x], reverse=True))
        return out

    def clusters(self):
        # V-7/V-11/V-13: III-A,C. SE and disconnected CM are not assigned a cluster.
        return [(sorted(self.subtree(i)), i) for i, s in enumerate(self.state) if s in HEADS]

    def observe(self, ctx):
        # V-1: III-B VIB and III-D JOIN. Exact current H-hop information, no packet delay/loss.
        self.ctx = ctx
        self.vib = []
        for i in range(ctx.n):
            seen, front = {i}, {i}
            for _ in range(self.H):
                front = {j for x in front for j in ctx.nb[x]} - seen
                seen.update(front)
            self.vib.append(seen - {i})
        # V-2: III-B Eq. (1), III-G. Euclidean relative velocity, no direction filter.
        self.metric = [float(np.linalg.norm(ctx.vel[list(v)] - ctx.vel[i], axis=1).mean()) if v else 0.
                       for i, v in enumerate(self.vib)]

    def order(self, nodes):
        return sorted(nodes, key=lambda i: (self.metric[i], i))

    def unlink(self, i):
        p = self.parent[i]
        if p >= 0:
            self.children[p].remove(i); self.member[p] -= 1
            if self.member[p] == 0: self.empty_since[p] = self.ctx.t
        self.parent[i] = -1

    def enter_se(self, i):
        # V-9: III-C HELLO state / CM_TIMER. Detach direct children now, change their state next tick.
        self.unlink(i)
        for child in sorted(self.children[i]): self.parent[child] = -1
        self.children[i].clear(); self.member[i] = 0
        self.state[i] = 'SE'; self.hop[i] = 0; self.next_se[i] = self.ctx.t
        # V-10: Algorithm 1 lines 2,9,11,19. Reset on SE entry; reliable eligible JOIN never sets it.
        self.try_connect[i].clear()
        self.ev['enter_se'] += 1

    def attach(self, i, p):
        self.state[i] = 'CM'; self.parent[i] = p
        self.children[p].add(i); self.member[p] += 1
        self.hop[i] = self.hop[p] + 1; self.last_heard[i] = self.ctx.t

    def election(self, i, join_only=False):
        # V-11/V-13: III-D and III-E opening, Algorithm 1 lines 1..19.
        # One-hop JOIN, heads first (ISO-CH included), then CM, each by (metric, id).
        for heads in (True, False):
            candidates = [p for p in self.ctx.nb[i]
                          if (self.state[p] in HEADS if heads else self.state[p] == 'CM')]
            for p in self.order(candidates):
                h = self.root(p)
                if h is None: continue
                cap = self.max_ch if heads else self.max_cm
                if self.member[p] >= cap or self.hop[p] >= self.H: continue
                # V-3: Algorithm 1 lines 3,12, aligned U in candidate filter, no TRY_CONNECT mutation.
                if len(self.subtree(h)) >= self.U:
                    self.ev['blocked_U'] += 1; continue
                self.attach(i, p); self.ev['join_ch' if heads else 'join_cm'] += 1
                return
        if not join_only:
            ses = [p for p in self.vib[i] if self.state[p] == 'SE']
            # V-11: Algorithm 1 lines 20..26 compare H-hop VIB, including self for the minimum.
            state = 'ISO-CH' if not ses else 'CH' if self.order(ses + [i])[0] == i else None
            if state is not None:
                self.state[i] = state; self.born[i] = self.ctx.t
                self.empty_since[i] = self.ctx.t; self.hop[i] = 0
                self.ev['elect_iso' if state == 'ISO-CH' else 'elect_ch'] += 1
                return
        self.next_se[i] = self.ctx.t + self.se_timer  # V-11: III-C, wait only after first attempt.

    def merge(self):
        # V-4/V-5: III-E feasibility uses <= MAXMEMBER and <= H after merge.
        # V-2/V-3: no direction condition, merged total <= U.
        heads = self.order(i for i, s in enumerate(self.state) if s in HEADS)
        pairs = [(a, b) for k, a in enumerate(heads) for b in heads[k+1:] if self.ctx.a[a, b]]
        old = self.adjacent_since
        self.adjacent_since = {tuple(sorted((a, b))): old[tuple(sorted((a, b)))]
                               if tuple(sorted((a, b))) in old else self.ctx.t for a, b in pairs}
        for a, b in pairs:
            if self.state[a] not in HEADS or self.state[b] not in HEADS: continue
            if self.ctx.t - self.adjacent_since[tuple(sorted((a, b)))] < self.merge_timer: continue
            left, right = self.subtree(a), self.subtree(b)
            if len(left) + len(right) > self.U: continue
            if self.member[a] + 1 > self.max_ch or self.member[b] > self.max_cm: continue
            if max(self.hop[x] for x in right) + 1 > self.H: continue
            self.attach(b, a)
            for x in right:
                if x != b: self.hop[x] += 1
            self.ev['merge'] += 1

    def init(self, ctx):
        # V-7: III-C IN replaced by repeated Algorithm 1, no V-14 at tick 0.
        self.reset(ctx.n); self.observe(ctx); self.ev = Counter()
        while True:
            before = self.state[:]
            for i in self.order(i for i, s in enumerate(self.state) if s == 'SE'): self.election(i)
            if self.state == before: break
        self.born = [-self.ch_timer] * ctx.n
        self.previous_vib = self.vib

    def step(self, ctx):
        # V-11: six fixed phases replacing the asynchronous III-C..E rules.
        self.ev = Counter(); self.observe(ctx)  # 1. VIB and metric.
        entered = set(); detached = set()
        # 2. V-9: decide from start-of-step parents, then transition together.
        for i, s in enumerate(self.state):
            if s != 'CM': continue
            p = self.parent[i]
            if p < 0:
                entered.add(i); detached.add(i)
            elif ctx.a[i, p]: self.last_heard[i] = ctx.t
            elif ctx.t - self.last_heard[i] >= self.cm_timer: entered.add(i)
        for i in sorted(entered): self.enter_se(i)
        self.ev['detached_cm_to_se'] += len(detached)
        # 3. III-C CH_TIMER, V-8/V-12/V-13 ISO timer and new VIB neighbours.
        for i, s in enumerate(self.state):
            if s == 'CH' and self.member[i] == 0 and ctx.t - self.empty_since[i] >= self.ch_timer:
                self.enter_se(i); entered.add(i); self.ev['ch_to_se'] += 1
            elif s == 'ISO-CH' and ctx.t - self.born[i] >= self.iso_ch_timer:
                if self.member[i]:
                    self.state[i] = 'CH'; self.ev['iso_to_ch'] += 1
                elif any(self.state[j] in HEADS + ('CM',) for j in self.vib[i] - self.previous_vib[i]):
                    self.enter_se(i); entered.add(i); self.ev['iso_to_se'] += 1
        self.merge()  # 4. V-11/V-13, III-E, ISO-CH participates.
        # 5. Newly SE nodes run now, together with expired SE timers, in one ordered pass.
        for i in self.order(i for i, s in enumerate(self.state) if s == 'SE' and ctx.t >= self.next_se[i]):
            self.election(i)
            if i in entered and self.state[i] != 'SE': self.ev['se_same_tick_exit'] += 1
        # 6. V-14: plan-only small-cluster option, unlike methods.py has two-tick head grace.
        if self.small == 'dissolve':
            small = [(g, h) for g, h in self.clusters() if len(g) < self.L and ctx.t - self.born[h] >= self.ch_timer]
            nodes = [i for g, h in small for i in g]
            for i in sorted(nodes): self.enter_se(i)
            self.ev['dissolve'] += len(small)
            for i in self.order(nodes):
                self.election(i, join_only=True)  # Algorithm 1 lines 1..19 only, SE_TIMER starts now.
        self.previous_vib = self.vib

"""Q62 external starts. The four maintenance methods are inherited unchanged."""
from collections import Counter, deque
import methods as M
import vmasc as V


class DSWCA(M.DSWCA):
    def init_from(self, groups, heads, ctx):
        self.cl = {h: set(g) for g, h in zip(groups, heads)}
        self.pending = set(range(ctx.n)) - set().union(*self.cl.values())
        self.ev = M._ev(heads=len(self.cl), pending=len(self.pending))


class CWCA(M.CWCA):
    def init_from(self, groups, heads, ctx):
        self.cl = {i: dict(head=h, members=set(g), backup=None)
                   for i, (g, h) in enumerate(zip(groups, heads))}
        self.next_id = len(self.cl)
        self.off = set(range(ctx.n)) - set().union(*(c['members'] for c in self.cl.values()))
        self.mmiss, self.hmiss = {}, {}
        self.ev = M._ev(heads=len(self.cl), off=len(self.off))
        for c in self.cl.values():
            self.elect_backup(ctx, c, self.ev)


class FWCA(M.FWCA):
    def init_from(self, groups, heads, ctx):
        assigned = set().union(*(set(g) for g in groups))
        self.st = dict(ch=set(heads), cm={v: h for g, h in zip(groups, heads) for v in g if v != h},
                       off=set(range(ctx.n)) - assigned)
        self.ev = M._ev(heads=len(heads), off=len(self.st['off']))


class VMaSC(V.VMaSC):
    def init_from(self, groups, heads, ctx):
        self.reset(ctx.n)
        self.observe(ctx)
        self.born = [ctx.t] * ctx.n
        self.empty_since = [ctx.t] * ctx.n
        self.last_heard = [ctx.t] * ctx.n
        self.next_se = [ctx.t] * ctx.n
        for g, h in zip(groups, heads):
            self.state[h] = 'CH'
            unseen = set(g) - {h}
            todo = deque([h])
            while todo:
                p = todo.popleft()
                for v in sorted(unseen & ctx.nbset[p]):
                    self.attach(v, p)
                    unseen.remove(v)
                    todo.append(v)
        self.previous_vib = self.vib
        self.adjacent_since = {tuple(sorted((a, b))): ctx.t
                               for i, a in enumerate(heads) for b in heads[i+1:] if ctx.a[a, b]}
        self.ev = Counter()

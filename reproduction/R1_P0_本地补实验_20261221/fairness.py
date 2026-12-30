"""A shared release-time policy on unmodified methods' native output streams."""
from math import ceil

from common import ARMS, LIMIT, OUT, R, canonical, initial, inputs, read, write
from timing import run

POLICIES = ('native', 'direct', 'components', 'whole')
REFERENCES = ('frozen', 'heads_only')


class Graphs:
    def __init__(self, trace):
        self.positions, self.r, self.N = trace.positions, trace.r, trace.N
        self.graphs = [None] + [trace.adjacency(t) for t in range(1, LIMIT + 1)]

    def adjacency(self, t):
        return self.graphs[t]


def baseline(tr, n, c, u, g, h, arm):
    obj = R.make_arms(dict(unit=u, N=n, L=c[0], U=c[1], H=c[2]), arm)
    obj.init_from(g, h, R.context(tr, 1, *c))
    installed = canonical(zip(g, h))
    pending = None
    frames, events = [], []
    for t in range(1, LIMIT + 1):
        if pending is not None and pending[0] == t:
            installed = pending[1]
            pending = None
        frames.append(installed)
        if t < LIMIT and pending is None:
            seconds, cpu = R.step_time(obj, R.context(tr, t, *c))
            release = t + max(1, ceil(seconds))
            pending = release, canonical(R.snapshot(obj))
            ev = dict(t=t, seconds=seconds, cpu_s=cpu, release=release,
                      proposal=pending[1], state_events=obj.ev)
            if arm == 'O2s':
                ev['observations'] = [obj.mmiss.copy(), obj.hmiss.copy()]
            elif arm == 'Vs':
                ev['observations'] = [obj.last_heard[:], sorted(
                    (a, b, s) for (a, b), s in obj.adjacent_since.items())]
            events.append(ev)
    return dict(frames=frames, events=events)


class Review:
    def __init__(self, check):
        self.check = check
        self.cache = {}
        self.head_scores = {}

    def head(self, g, h):
        if g not in self.cache:
            best = self.check.best_head(g) if self.check.L <= len(g) <= self.check.U else None
            self.cache[g] = best[1] if best else None
        return h if self.cache[g] is None else self.cache[g]

    def normalize(self, part):
        return tuple((g, self.head(g, h)) for g, h in part)

    def score(self, part):
        n = 0
        for g, h in part:
            if (g, h) not in self.head_scores:
                self.head_scores[g, h] = len(g) if self.check.head_ok(g, h) else 0
            n += self.head_scores[g, h]
        return n


def components(old, new):
    owner = {}

    def root(v):
        while owner[v] != v:
            owner[v] = owner[owner[v]]
            v = owner[v]
        return v

    for g, h in old + new:
        for v in g:
            owner.setdefault(v, v)
        leader = root(g[0])
        for v in g[1:]:
            other = root(v)
            if leader != other:
                a, b = sorted((leader, other))
                owner[b] = a
                leader = a
    blocks = {}
    for index, part in enumerate((old, new)):
        for g, h in part:
            blocks.setdefault(root(g[0]), [[], []])[index].append((g, h))
    return sorted((key, pair) for key, pair in blocks.items())


def install(review, old, new, policy):
    if old == new:
        return old, []
    before, after = set(old), set(new)
    common = before & after
    left, right = tuple(sorted(before - common)), tuple(sorted(after - common))
    if policy == 'whole':
        blocks = [(-1, (old, new))]
        output = []
    else:
        blocks = components(left, right)
        output = list(common)
    events = []
    for key, (a, b) in blocks:
        x, y = review.score(a), review.score(b)
        accepted = y >= x
        events.append([key, x, y, accepted])
        output.extend(b if accepted else a)
    return tuple(sorted(output)), events


def run_fairness(r, c, cpu):
    u, g, h = initial(r, c)
    print('fairness start', cpu, u, flush=True)
    tr = inputs.trace(r)
    directory = OUT / 'raw' / u
    cached_graphs = Graphs(tr)
    ref = read(directory / 'A0.json.gz') if r['block'] == 0 else run(tr, r, c, u, g, h)
    producers = {'TRrs': dict(frames=ref['frames'], events=ref['events'])}
    producers.update((arm, baseline(cached_graphs, tr.N, c, u, g, h, arm))
                     for arm in ARMS if arm != 'TRrs')
    for p in producers.values():
        p['frames'] = [canonical(frame) for frame in p['frames']]
        for frame in p['frames']:
            nodes = [v for g, h in frame for v in g]
            assert len(nodes) == len(set(nodes)) and all(0 <= v < tr.N for v in nodes)
            assert all(h in g for g, h in frame)
    first = canonical(zip(g, h))
    deployed = {(arm, policy): first for arm in ARMS for policy in ('components', 'whole')}
    archive = {arm: {policy: dict(frames=[], served=[], events=[])
                     for policy in POLICIES} for arm in ARMS}
    refs = {policy: dict(frames=[], served=[]) for policy in REFERENCES}

    for t in range(1, LIMIT + 1):
        review = Review(R.Checker(cached_graphs.adjacency(t), *c))
        for label, part in [('frozen', first), ('heads_only', review.normalize(first))]:
            refs[label]['frames'].append(part)
            refs[label]['served'].append(review.score(part))
        for arm in ARMS:
            raw = producers[arm]['frames'][t - 1]
            direct = review.normalize(raw)
            current = {'native': raw, 'direct': direct}
            for policy in ('components', 'whole'):
                old = review.normalize(deployed[arm, policy])
                out, events = install(review, old, direct, policy)
                score = review.score(out)
                assert score >= review.score(old)
                current[policy] = deployed[arm, policy] = out
                archive[arm][policy]['events'].append(events)
            for policy, part in current.items():
                archive[arm][policy]['frames'].append(part)
                archive[arm][policy]['served'].append(review.score(part))
    assert archive['TRrs']['native']['served'] == ref['served']
    write(directory / 'fairness.json.gz', dict(unit=u, N=r['N'], motion=r['mobility'],
          block=r['block'], cpu=cpu, constraint=c, start=first,
          producers={arm: p['events'] for arm, p in producers.items()},
          arms=archive, references=refs))
    print('fairness done', cpu, u, flush=True)

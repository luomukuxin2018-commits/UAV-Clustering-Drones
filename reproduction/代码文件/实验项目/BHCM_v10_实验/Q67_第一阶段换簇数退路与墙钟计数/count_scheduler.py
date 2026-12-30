# Copied without algorithm changes from Q64/b3ep/a4_improve.py:68-116.
class _CountStop:
    """[Q35 E1] q20lib._WallStop without the wall-clock phase: ends the attempt loop after `attempts` attempts."""
    def __init__(self, attempts):
        self.attempts = attempts; self.stopped = False

    def due(self, units):
        if units >= self.attempts: self.stopped = True; return ['end']
        return []

    def done(self):
        return self.stopped


def multistart_sched(data, seed, deadline, attempts, kstar_first=False):
    """q20lib.multistart_keep with rcb_sched in place of rcb_keep (statement for statement otherwise)."""
    a = data['adjacency']; c = data['constraints']; n = len(a); L, U, H = c['L'], c['U'], c['H']
    # [Q35 E1] count version: the 20 s wall phase (_WallStop) is replaced by the attempt cap alone (_CountStop); the
    # local moves below had only deadline - 1 checks, with deadline = inf in B3E+, so they run to their natural end as before
    snap = None; done = 0; near = []; log = []
    if True:
        d = dict(data, nb=lib.neighbours(a)); stop = _CountStop(attempts)
        log, snaps, near = rcb_sched(d, seed, attempts, budget=stop, kstar_first=kstar_first)
        snap = snaps['end']; done = len(log)
    feasible = snap['feasible'] if snap else 0
    if snap is None or snap['best'] is None:
        return dict(status='failure', partition=None, attempts=done, attempt_cap=attempts, feasible_starts=feasible, near=near, log=log)
    rank, parts, centers = snap['best']; k = len(parts); moves = 0
    rng = np.random.default_rng(); rng.bit_generator.state = snap['rng_state']
    while True:
        improved = False
        for i in rng.permutation(k):
            i = int(i)
            for j in range(i + 1, k):
                if not any(a[u, v] for u in parts[i] for v in parts[j]): continue
                proposals = []
                if len(parts[i]) > L and len(parts[j]) < U:
                    proposals += [(u, None) for u in parts[i]]
                if len(parts[j]) > L and len(parts[i]) < U:
                    proposals += [(None, v) for v in parts[j]]
                proposals += [(u, v) for u in parts[i] for v in parts[j] if a[u, v]]
                for u, v in proposals:
                    mi = [x for x in parts[i] if x != u] + ([] if v is None else [v]); mj = [x for x in parts[j] if x != v] + ([] if u is None else [u])
                    ci = im.center(a, mi, H); cj = im.center(a, mj, H)
                    if ci and cj and ci[0] + cj[0] < centers[i][0] + centers[j][0]:
                        parts[i], parts[j], centers[i], centers[j] = mi, mj, ci, cj; moves += 1; improved = True; break
        if not improved: break
    return dict(status='success', partition=[{'members': sorted(m), 'head': h[1]} for m, h in zip(parts, centers)],
                attempts=done, attempt_cap=attempts, feasible_starts=feasible, accepted_local_moves=moves, K=k,
                first_feasible_attempt=snap['first_feasible'], near=near, log=log)

"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/a4_improve.py (top-level nodes: KSTAR_SHARE, rcb_sched, multistart_sched). Only the edits listed in EDITS.md differ."""
import math, time
import numpy as np
from bhcm.vendor import internal_multistart as im
from . import q14lib as lib
from . import alg1_a4
from . import q20lib as q
from . import q21run as R


KSTAR_SHARE = 0.75


def rcb_sched(data, seed, n_attempts, budget=None, keep=q.NEAR, kstar_first=False):
    """q20lib.rcb_keep; kstar_first=False gives the original K rotation (checked by `check`)."""
    a = data['adjacency']; c = data['constraints']; n = len(a)
    nb = data['nb']; rng = np.random.default_rng(seed); L, U, H = c['L'], c['U'], c['H']
    best = None; feasible = 0; log = []; snaps = {}; repaired = 0; repair_tries = 0; diag = 0.0; lib.reset_work()
    ks = sorted(range(c['Kmin'], c['Kmax'] + 1), key=lambda k: (abs(k - c['Kstar']), k))
    others = [k for k in ks if k != c['Kstar']]; kstar_ok = False; n_other = 0
    near = []
    t0 = lib.cpu()

    def split(m, k, attempt):
        if k == 1: return [m]
        q.W['S'] += len(m); kl = k // 2; kr = k - kl
        low = max(kl * L, len(m) - kr * U); high = min(kl * U, len(m) - kr * L)
        if low > high: return None
        cut = int(np.clip(round(len(m) * kl / k), low, high))
        if attempt % 3 and low < high: cut = int(rng.integers(low, high + 1))
        order = lib.fiedler_order(nb, m, rng, attempt % 4 != 0)
        left = split(order[:cut], kl, attempt); right = split(order[cut:], kr, attempt)
        return left + right if left is not None and right is not None else None

    attempts = 0
    while attempts < n_attempts and not (budget and budget.done()):
        if not kstar_first:
            k = ks[(attempts // 8) % len(ks)]
        elif kstar_ok or attempts < KSTAR_SHARE * n_attempts or not others:
            k = c['Kstar']
        else:
            k = others[(n_other // 8) % len(others)]; n_other += 1
        parts = split(list(range(n)), k, attempts); attempts += 1
        rec = dict(k=k)
        if parts is None:
            rec.update(ok=0, bad=-1)
        else:
            centers = [lib.center(nb, m, H) for m in parts]
            bad = [i for i, x in enumerate(centers) if x is None]
            d0 = lib.cpu(); rec.update(bad=len(bad), disc=sum(1 for i in bad if not lib.connected(nb, parts[i], count=False)))
            if bad:
                near.append(dict(rank=[abs(k - c['Kstar']), len(bad), attempts], k=k, parts=[sorted(m) for m in parts],
                                 heads=[None if x is None else x[1] for x in centers]))
                near.sort(key=lambda r: r['rank']); del near[keep:]
            diag += lib.cpu() - d0
            ok = all(x is not None for x in centers); rec['ok'] = int(ok)
            if ok:
                feasible += 1; cost = sum(x[0] for x in centers); rank = (abs(k - c['Kstar']), cost, k)
                if k == c['Kstar']: kstar_ok = True
                if best is None or rank < best[0]: best = (rank, [list(m) for m in parts], centers)
        rec.update(cpu=round(lib.cpu() - t0 - diag, 4), E=q.W['E'], S=q.W['S'], F=q.W['F']); log.append(rec)
        for key in (budget.due(attempts) if budget else []):
            snaps[key] = dict(best=lib._copy_best(best), feasible=feasible, rng_state=rng.bit_generator.state, cpu=lib.cpu() - t0 - diag,
                              repaired=repaired, repair_tries=repair_tries, work=lib.work(), units=attempts, first_feasible=lib._first_ok(log))
    return log, snaps, near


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

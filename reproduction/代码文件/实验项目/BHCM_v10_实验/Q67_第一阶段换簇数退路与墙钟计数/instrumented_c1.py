# Source: Q64/b3ep/c1.py:1-99 (Q51 differs only in docstring).
# Additions only: attempt counters and finish-branch labels; original Stop flow retained.
"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/c1.py (top-level nodes: Stop, cuts_with_hook, finish_i1i2). Only the edits listed in EDITS.md differ."""
import math
import numpy as np
from b3ep import a4_improve as A
R, q, lib, alg1_a4 = A.R, A.q, A.lib, A.alg1_a4


COUNTS = {}


class Stop(Exception):
    pass


def cuts_with_hook(data, row, stop_at_first):
    """a4_improve.multistart_sched(kstar_first=True) with the C1 hook. Returns (ms or None, first) where first =
    dict(attempt, cpu, source, partition, J) of the first legal K* partition (None if none during the cuts)."""
    a = data['adjacency']; nb = lib.neighbours(a); dist = q.Dist(nb); L, U, H = row['L'], row['U'], row['H']; Ks = row['Kstar']
    c0 = q.cpu(); first = {}; seen = {'n': 0}
    orig_center = lib.center

    # the hook sits in rcb_sched's per-attempt loop through near-miss / feasible bookkeeping: wrap _first_ok-free path by
    # re-running the same statements here (copy of a4_improve.rcb_sched with the hook added)
    def rcb(d, seed, n_attempts, budget=None, keep=q.NEAR):
        c = d['constraints']; n = len(a); rng = np.random.default_rng(seed)
        best = None; feasible = 0; log = []; snaps = {}; diag = 0.0; lib.reset_work()
        ks = sorted(range(c['Kmin'], c['Kmax'] + 1), key=lambda k: (abs(k - c['Kstar']), k))
        others = [k for k in ks if k != c['Kstar']]; kstar_ok = False; n_other = 0; near = []; t0 = lib.cpu()

        def split(m, k, attempt):
            if k == 1: return [m]
            q.W['S'] += len(m); kl = k // 2; kr = k - kl
            low = max(kl * L, len(m) - kr * U); high = min(kl * U, len(m) - kr * L)
            if low > high: return None
            cut = int(np.clip(round(len(m) * kl / k), low, high))
            if attempt % 3 and low < high: cut = int(rng.integers(low, high + 1))
            order = lib.fiedler_order(d['nb'], m, rng, attempt % 4 != 0)
            left = split(order[:cut], kl, attempt); right = split(order[cut:], kr, attempt)
            return left + right if left is not None and right is not None else None

        attempts = 0
        while attempts < n_attempts and not (budget and budget.done()):
            if kstar_ok or attempts < A.KSTAR_SHARE * n_attempts or not others: k = c['Kstar']
            else: k = others[(n_other // 8) % len(others)]; n_other += 1
            COUNTS["attempts"] += 1
            COUNTS["other_attempts"] += int(k != Ks)
            parts = split(list(range(n)), k, attempts); attempts += 1
            rec = dict(k=k)
            if parts is None:
                rec.update(ok=0, bad=-1)
            else:
                centers = [lib.center(d['nb'], m, H) for m in parts]
                bad = [i for i, x in enumerate(centers) if x is None]
                d0 = lib.cpu(); rec.update(bad=len(bad), disc=sum(1 for i in bad if not lib.connected(d['nb'], parts[i], count=False)))
                if bad:
                    near.append(dict(rank=[abs(k - c['Kstar']), len(bad), attempts], k=k, parts=[sorted(m) for m in parts],
                                     heads=[None if x is None else x[1] for x in centers]))
                    near.sort(key=lambda r: r['rank']); del near[keep:]
                diag += lib.cpu() - d0
                ok = all(x is not None for x in centers); rec['ok'] = int(ok)
                if ok:
                    COUNTS["other_feasible_attempts"] += int(k != Ks)
                    feasible += 1; cost = sum(x[0] for x in centers); rank = (abs(k - c['Kstar']), cost, k)
                    if k == c['Kstar']: kstar_ok = True
                    if best is None or rank < best[0]: best = (rank, [list(m) for m in parts], centers)
                # ---- C1 hook (outside the original statements) ----
                if k == Ks and not first:
                    if ok:
                        first.update(attempt=attempts, cpu=q.cpu() - c0, source='cut', J=sum(x[0] for x in centers),
                                     partition=[dict(members=sorted(m), head=x[1]) for m, x in zip(parts, centers)])
                    elif not any(len(m) < L or len(m) > U for m in parts):
                        seen['n'] += 1
                        miss = dict(k=k, parts=[sorted(m) for m in parts], heads=[None if x is None else x[1] for x in centers])
                        b, _ = q.s1(nb, q.near_centers(nb, miss, dist), dist, L, U, H, q.cpu())
                        if b is not None and b['K'] == Ks:
                            first.update(attempt=attempts, cpu=q.cpu() - c0, source='repair', J=b['J'], partition=b['partition'])
                    if first and stop_at_first: raise Stop
            rec.update(cpu=round(lib.cpu() - t0 - diag, 4)); log.append(rec)
            for key in (budget.due(attempts) if budget else []):
                snaps[key] = dict(best=lib._copy_best(best), feasible=feasible, rng_state=rng.bit_generator.state, cpu=lib.cpu() - t0 - diag,
                                  repaired=0, repair_tries=0, work=lib.work(), units=attempts, first_feasible=lib._first_ok(log))
        return log, snaps, near

    saved = A.rcb_sched; A.rcb_sched = lambda d, seed, n, budget=None, keep=q.NEAR, kstar_first=False: rcb(d, seed, n, budget, keep)
    try:
        ms = A.multistart_sched(data, row['seed'], math.inf, alg1_a4.A4_ATTEMPTS[row['N']], kstar_first=True)
    except Stop:
        ms = None
    finally:
        A.rcb_sched = saved
    first['repairs_tried'] = seen['n']
    return ms, first


def finish_i1i2(data, row, ms):
    """The I1I2 path after the cuts (same statements as improve4.start_point)."""
    a = data['adjacency']; nat = R.metrics(a, ms['partition'], row); s1 = None
    if nat['legal'] and not nat['Kstar_hit']:
        near = [m for m in ms['near'] if m['k'] == row['Kstar']]
        if near:
            rep = R.s1_repair(data, row, near); m = R.metrics(a, rep['partition'], row)
            if m['legal'] and m['Kstar_hit']:
                s1 = rep
                COUNTS['branch'] = 'second_K'
    if s1 is None:
        COUNTS['branch'] = 'other_K_polish' if nat['legal'] else 'second_all'
        s1 = R.s1_polish(data, row, ms['partition'], nat['J']) if nat['legal'] else R.s1_repair(data, row, ms['near'])
    return s1['partition']

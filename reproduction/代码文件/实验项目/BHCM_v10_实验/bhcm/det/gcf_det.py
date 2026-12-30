"""Q12 copy of bhcm/vendor/gcf.py (SHA-256 e0dec991…784b2e): _pool, cold, quality on the virtual clock.

Line-by-line the frozen logic; the only changes are
(1) every time.perf_counter() becomes clk.now(), thresholds unchanged (phase t0+.55B, master 8 s, Qc=D-1, D);
(2) clk.charge(op, size) after each unit of work (deviations.md D3);
(3) milp goes through clk.milp (node_limit from the remaining virtual time, HiGHS 16 -> status 1);
(4) clk.hit(name) where a threshold truncates.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from ..vendor.gcf import _hash, _center, _matrix, _numeric_ok
from ..vendor.primitives import induced_distances, best_head
from ..vendor.validation import validate_partition


def _pool(clk, a, positions, L, U, H, seed, t0, B, deadline, tag):
    n = len(a); rng = np.random.default_rng(seed); pool = {}; phase = min(deadline, t0 + .55 * B)
    xy = np.asarray(positions, float)[:, :2]
    for round_id in range(8):
        for root0 in rng.permutation(n):
            if clk.now() >= phase:
                clk.hit(tag + ':phase')
                return list(pool)
            root = int(root0); jitter = np.zeros(n) if round_id == 0 else rng.uniform(0, .65, n)
            scores = np.sum((xy - xy[root]) ** 2, axis=1) / (500.0 ** 2) + jitter
            members = [root]
            while len(members) < U:
                d = induced_distances(a, members, root)
                frontier = set()
                for v in members:
                    if d[v] < H: frontier.update(map(int, np.flatnonzero(a[v])))
                frontier.difference_update(members)
                if not frontier: break
                members.append(min(frontier, key=lambda v: (scores[v], v)))
                if len(members) >= L:
                    m = tuple(sorted(members))
                    if _center(a, m, H) is not None: pool.setdefault(m, None)
            clk.charge('pool_root', n)
    return list(pool)


def _nnz(n, pool, extra_rows):
    return sum(len(m) for m in pool) + sum(len(terms) for _, terms in extra_rows)


def cold(clk, adjacency, positions, L=8, U=12, H=3, preferred_k=10, seed=0, budget=30., origin=None, deadline=None):
    t0 = clk.now() if origin is None else origin
    D = t0 + budget if deadline is None else deadline
    if L < 2: raise ValueError('frozen cold prefix supports L>=2 only')
    if type(seed) is not int or not 0 <= seed <= 2147483647: raise ValueError('GCF seed must be integer in [0,2147483647]')
    a = np.asarray(adjacency, bool); n = len(a)
    pool = _pool(clk, a, positions, L, U, H, seed, t0, budget, D, 'cold_pool')
    meta = {'method': 'GCF-Init', 'pool': [list(m) for m in pool], 'pool_hash': _hash(pool), 'seed': int(seed), 'retries': 0, 'global_infeasible': False}
    def fail(status, **kw): return dict(meta, status=status, partition=None, **kw)
    if not pool: return fail('timeout' if clk.now() >= D else 'failure', reason='empty restricted pool')
    m = len(pool); ones = [(j, 1) for j in range(m)]
    extra = [(n, ones), (n + 1, ones + [(m, -1)]), (n + 2, ones + [(m, 1)])]
    matrix = _matrix(n, pool, extra); nnz = _nnz(n, pool, extra)
    clk.charge('gcf_matrix', nnz)
    lo = np.r_[np.ones(n), (n + U - 1) // U, -np.inf, preferred_k]
    hi = np.r_[np.ones(n), n // L, preferred_k, np.inf]
    master_D = min(D, clk.now() + 8.)
    if clk.now() >= master_D: clk.hit('cold_master:before'); return fail('timeout')
    objective = np.r_[np.zeros(m), 1.]
    for attempt in range(2):
        remaining = master_D - clk.now()
        if remaining <= 0: clk.hit('cold_master:attempt'); return fail('timeout')
        result = clk.milp(objective, integrality=np.r_[np.ones(m), 0], bounds=Bounds(np.zeros(m + 1), np.r_[np.ones(m), np.inf]), constraints=LinearConstraint(matrix, lo, hi),
                          options={'time_limit': remaining, 'mip_rel_gap': 0., 'presolve': attempt == 0, 'threads': 1, 'random_seed': int(seed)}, nnz=nnz, site='cold_master')
        meta['solver_status'] = int(result.status)
        if result.x is None: return fail('timeout' if result.status == 1 else 'failure', reason={2: 'restricted_pool_infeasible', 1: 'pool_timeout_unknown'}.get(int(result.status), 'pool_solver_error'))
        if _numeric_ok(result.x, m, matrix, lo, hi): break
        if attempt == 1 or clk.now() >= master_D: return fail('failure', reason='invalid numeric incumbent')
        meta['retries'] = 1
    selected = [pool[j] for j, x in enumerate(result.x[:m]) if x > .5]
    partition = []
    for mm in selected:
        partition.append({'head': _center(a, mm, H), 'members': list(mm)})
        clk.charge('center', len(mm))
    validation = validate_partition(a, partition, L, U, H)
    clk.charge('validate', n)
    if not validation.valid: return fail('failure', reason='independent output validation', validation_errors=validation.errors, raw_partition=partition)
    meta['partition_hash'] = _hash(partition)
    if clk.now() > D: clk.hit('cold:D'); return fail('timeout', raw_partition=partition)
    return dict(meta, status='success', partition=partition, distance_sum=validation.distance_sum, K=len(partition))


def quality(clk, adjacency, positions, L=8, U=12, H=3, preferred_k=10, seed=0, budget=30., origin=None, deadline=None):
    t0 = clk.now() if origin is None else origin; D = t0 + budget if deadline is None else deadline; Qc = D - 1.
    a = np.asarray(adjacency, bool); n = len(a)
    baseline = cold(clk, a, positions, L, U, H, preferred_k, seed, budget, t0, D)
    meta = {'method': 'GCF-Init-Q', 'baseline': baseline, 'quality_reserve_seconds': 1., 'quality_action': 'baseline'}
    if baseline['status'] != 'success': return dict(meta, status=baseline['status'], partition=None)
    incumbent = [dict(head=c['head'], members=list(c['members'])) for c in baseline['partition']]
    k = len(incumbent); cost = baseline['distance_sum']
    def finish(reason=None, stop=False):
        check = validate_partition(a, incumbent, L, U, H, target_k=k)
        clk.charge('validate', n)
        if clk.now() > D: clk.hit('quality:D')
        status = 'success' if check.valid and clk.now() <= D else 'timeout' if clk.now() > D else 'failure'
        return dict(meta, status=status, partition=incumbent if status == 'success' else None, raw_partition=incumbent if status != 'success' else None, distance_sum=check.distance_sum if status == 'success' else None, K=k, reason=reason, supervisor_stop=stop)
    if clk.now() >= Qc: clk.hit('quality_Qc:before_rehead'); return finish('quality deadline before rehead')
    reheaded = []
    for cluster in incumbent:
        if clk.now() >= Qc: clk.hit('quality_Qc:rehead'); return finish('quality deadline during rehead')
        c = best_head(a, cluster['members'], H)
        clk.charge('pbh', len(cluster['members']))
        if c is None: return finish('illegal baseline column', True)
        reheaded.append({'head': c.head, 'members': list(c.members)})
    check = validate_partition(a, reheaded, L, U, H, target_k=k)
    clk.charge('validate', n)
    if not check.valid: return finish('invalid head-only proposal', True)
    if not clk.now() < Qc: clk.hit('quality_Qc:head_only')
    if clk.now() < Qc and check.distance_sum < cost:
        incumbent = reheaded; cost = check.distance_sum; meta['quality_action'] = 'head_only'
    if len(baseline['pool']) + len(incumbent) > 4096: return finish('pre-dedup pool cap')
    columns = {}
    for members in [c['members'] for c in baseline['partition']] + baseline['pool']:
        if clk.now() >= Qc: clk.hit('quality_Qc:columns'); return finish('quality deadline during columns')
        key = tuple(sorted(members))
        if key in columns:
            clk.charge('q_dup', len(key))
            continue
        if len(set(key)) != len(key) or not L <= len(key) <= U or any(v < 0 or v >= n for v in key): return finish('illegal captured membership', True)
        c = best_head(a, key, H)
        clk.charge('pbh', len(key))
        if c is None: return finish('illegal captured column', True)
        columns[key] = c
    candidates = list(columns.values()); pool = [c.members for c in candidates]; m = len(pool)
    extra = [(n, [(j, 1) for j in range(m)]), (n + 1, [(j, c.distance_sum) for j, c in enumerate(candidates)])]
    matrix = _matrix(n, pool, extra); nnz = _nnz(n, pool, extra)
    clk.charge('gcf_matrix', nnz)
    lo = np.r_[np.ones(n), k, -np.inf]; hi = np.r_[np.ones(n), k, cost]; objective = np.array([c.distance_sum for c in candidates], float)
    remaining = Qc - clk.now()
    if remaining <= 0: clk.hit('quality_Qc:before_master'); return finish('quality deadline before master')
    result = clk.milp(objective, integrality=np.ones(m), bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lo, hi),
                      options={'time_limit': remaining, 'mip_rel_gap': 0., 'presolve': True, 'threads': 1, 'random_seed': int(seed)}, nnz=nnz, site='quality_master')
    meta['quality_solver_status'] = int(result.status)
    if result.status not in (0, 1): return finish('unexpected quality solver status', True)
    if clk.now() >= Qc: clk.hit('quality_Qc:after_master'); return finish('quality deadline after master')
    if result.x is None: return finish('no quality incumbent', result.status == 0)
    if not _numeric_ok(result.x, m, matrix, lo, hi): return finish('invalid quality numeric incumbent', True)
    selected = [c for c, x in zip(candidates, result.x) if x > .5]
    proposal = [{'head': c.head, 'members': list(c.members)} for c in selected]
    check = validate_partition(a, proposal, L, U, H, target_k=k)
    clk.charge('validate', n)
    if not check.valid or check.distance_sum > cost: return finish('invalid quality exact cover', True)
    if result.status == 0 and (result.fun is None or not np.isfinite(result.fun) or abs(float(result.fun) - check.distance_sum) > 1e-5): return finish('quality objective mismatch', True)
    if clk.now() >= Qc: clk.hit('quality_Qc:after_verification'); return finish('quality deadline after verification')
    if check.distance_sum < cost: incumbent = proposal; cost = check.distance_sum; meta['quality_action'] = 'cover'
    return finish()

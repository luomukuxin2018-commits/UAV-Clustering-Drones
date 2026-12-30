"""R0 (plan section 5): the count version of B3E+ (b3ep/, text copy of the Q23/Q24 chain with the CPU stops replaced by
counts A1, A2, T and the new m rule) clusters the tick-0 graph once. Afterwards the members never change and every tick
the head of each legal cluster whose head fails the A_node check is re-elected with the Q33 rule (Checker.best_head, zero
latency). The start is block by block with the J2-R shell (plan section 5, review 06 must-fix 3, review 08 must-fix 2):
blocks with fewer than L UAVs and blocks failing Lemma 1 are not clustered (unserved); the total K of the other blocks is
round(2n/(L+U)) clamped into their allowed range and split over them with J2's component_counts rule; a one-cluster block
is the block with its J2 centre (unserved when there is none); a multi-cluster block runs the B3E+ count version on its
own with T_b = floor(T k_b / K); a block whose start and fallbacks all fail is unserved alone. Block 0 keeps the seed and
graph name of the former whole-subgraph start, so a graph with a single clustered block gives the former result exactly.
"""
import hashlib, json, math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import traces as T
from b3ep import q23run as Q23, c2_pairs as C2, q21run as R
from bhcm import baselines_partition as bp
from bhcm.maintenance2 import Checker
from bhcm.vendor.maint import bits

C2.tree_best = Q23.tree_best_pruned          # as Q24/Q25 arm_b3ep (W2-1 pruned re-split)


def seed_of(ns, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([ns, *parts], separators=(',', ':')).encode()).digest()[:8], 'big') % 2147483648


def blocks(a, L, U):
    """(clustered blocks, unserved blocks with reason) of one snapshot; each block = sorted UAV list."""
    keep, drop = [], []
    ncomp, lab = connected_components(csr_matrix(np.asarray(a, bool)), directed=False)   # same labels as traces.components
    for b in range(ncomp):
        c = np.flatnonzero(lab == b).tolist()
        if len(c) < L: drop.append((c, 'below_L'))
        elif not T.lemma1_ok(len(c), L, U): drop.append((c, 'lemma1'))
        else: keep.append(c)
    return keep, drop


def k_of(sizes, L, U):
    n = sum(sizes); lo = sum(math.ceil(c / U) for c in sizes); hi = sum(c // L for c in sizes)
    return min(max(round(2 * n / (L + U)), lo), hi), lo, hi


def start_block(sub, pos, L, U, H, N_unit, name, seed, k, caps, T_b):
    """B3E+ count version on one block (the former whole-subgraph start when there is one block). Returns (best, info)."""
    n = len(sub)
    data = dict(adjacency=sub, positions=pos, constraints=dict(L=L, U=U, H=H, Kmin=math.ceil(n / U), Kmax=n // L, Kstar=k))
    row = dict(id=name, graph=name, N=N_unit, L=L, U=U, H=H, Kstar=k, seed=seed)
    sp = Q23.start(data, row, caps['A1'], caps['A2'])
    info = dict(start_cpu_s=sp['cpu_s'], first=sp['first'], fallbacks=sp['fallbacks'],
                start_final={kk: sp['final'].get(kk) for kk in ('legal', 'K', 'J', 'hbar')})
    if not sp['final']['legal']:
        return None, dict(info, status='start_failed')
    rec = Q23.search(data, row, sp, 'W2-2', T_b, caps['m'])
    info.update(status='ok', final={kk: rec['final'].get(kk) for kk in ('legal', 'K', 'J', 'hbar', 'Kstar_hit')}, search_cpu_s=rec['arm_cpu_s'],
                search={kk: rec[kk] for kk in ('shakes', 'kept', 'shake_failed', 'tree_calls', 'big_calls', 'equal_moves', 'hbar_local', 'stop', 'no_improve_run')},
                timeline=rec['timeline'])
    return rec['best'], info


def start(a, xy, L, U, H, N_unit, unit_id, ns, caps):
    """B3E+ count version on the tick-0 graph, block by block. caps = dict(A1, A2, T, m). Returns dict(groups, info).
    With a single clustered block the info has the former top-level fields (plus per_block); with several, the top level
    holds the totals and per_block the block records."""
    keep, drop = blocks(a, L, U)
    info = dict(unserved_blocks=[dict(size=len(c), reason=r) for c, r in drop], n_blocks=len(keep) + len(drop))
    if not keep:
        return dict(groups=[], info=dict(info, status='no_block'))
    union = sorted(v for c in keep for v in c); n = len(union)
    K, klo, khi = k_of([len(c) for c in keep], L, U)
    info.update(subgraph_n=n, K=K, K_range=[klo, khi])
    alloc = bp.Problem(a[np.ix_(union, union)], xy[union], L, U, H, K).component_counts()
    assert alloc is not None and sum(k for _, k in alloc) == K
    groups, per = [], []
    for b, (members, k) in enumerate(alloc):
        glob = [union[i] for i in members]; sub = a[np.ix_(glob, glob)]
        if k == 1:
            c = bp.Problem(sub, xy[glob], L, U, H, 1).center(list(range(len(glob))))
            per.append(dict(b=b, size=len(glob), k=1, status='ok' if c is not None else 'k1_no_center'))
            if c is not None: groups.append((sorted(glob), glob[c[1]]))
            continue
        name = unit_id if b == 0 else f'{unit_id}-b{b}'
        seed = seed_of(ns, unit_id, 'R0') if b == 0 else seed_of(ns, unit_id, 'R0', b)
        T_b = caps['T'] if len(alloc) == 1 else int(math.floor(caps['T'] * k / K))
        best, binfo = start_block(sub, xy[glob], L, U, H, N_unit, name, seed, k, caps, T_b)
        per.append(dict(binfo, b=b, size=len(glob), k=k, T_b=T_b))
        if best is not None: groups += [([glob[v] for v in cl['members']], glob[cl['head']]) for cl in best]
    failed = [x for x in per if x['status'] != 'ok']
    info['unserved_blocks'] += [dict(size=x['size'], reason=x['status']) for x in failed]
    info['status'] = 'ok' if not failed else ('start_failed' if len(failed) == len(per) else 'partial')
    if len(per) == 1 and per[0]['k'] > 1:
        info.update({kk: v for kk, v in per[0].items() if kk not in ('b', 'size', 'k', 'T_b', 'status')})
    else:
        multi = [x for x in per if x['k'] > 1]
        info.update(start_cpu_s=sum(x['start_cpu_s'] for x in multi), search_cpu_s=sum(x.get('search_cpu_s', 0.) for x in multi),
                    blocks_failed=len(failed), uavs_failed=sum(x['size'] for x in failed))
    info['per_block'] = [{kk: v for kk, v in x.items() if kk != 'timeline'} for x in per]
    return dict(groups=groups, info=info)


def reelect(a, L, U, H, groups, heads):
    """Q33 head rule with zero latency: heads[i] -> best_head when the cluster is legal and its head fails head_ok."""
    chk = Checker(a, L, U, H); changed = 0
    for i, g in enumerate(groups):
        if chk.legal_cluster(bits(g)) and not chk.head_ok(g, heads[i]):
            heads[i] = chk.best_head(g)[1]; changed += 1
    return changed


class R0:
    """Arm object with the methods.py interface."""
    name = 'R0'

    def __init__(self, L, U, H, N_unit, unit_id, ns, caps):
        self.L, self.U, self.H, self.N_unit, self.unit_id, self.ns, self.caps = L, U, H, N_unit, unit_id, ns, caps

    def init(self, ctx):
        out = start(ctx.a, ctx.xy, self.L, self.U, self.H, self.N_unit, self.unit_id, self.ns, self.caps)
        self.groups = [sorted(g) for g, _ in out['groups']]; self.heads = [h for _, h in out['groups']]; self.info = out['info']
        self.ev = dict(checks=0, blocked_U=0, requests=0, reelect=reelect(ctx.a, self.L, self.U, self.H, self.groups, self.heads))

    def step(self, ctx):
        self.ev = dict(checks=len(self.groups), blocked_U=0, requests=0, reelect=reelect(ctx.a, self.L, self.U, self.H, self.groups, self.heads))

    def clusters(self):
        return list(zip(self.groups, self.heads))

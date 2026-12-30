"""Q41 link lifetime (plan 00_实验方案.md section 2, L1-L3). lifetimes, _pieces, block_graph and mixed_graph are text copies
of Q40_链路寿命起点检验_开发集/q40lib.py (SHA-256 792a660b..., kept as sources/q40lib_orig.py) with the 'short' arm dropped;
start_life is q40lib.start_arm with the start kernel swapped from Q35 tree_r0.start (Q40) to r0.start (the Q38 rule-G start,
counts A1, A2, T, m; the redo of a failed block gets the summed T_b of its pieces instead of the summed tree budget G_b).

  L1  predicted lifetime of an edge (i, j) of a(t): with v = P[t] - P[t - 1], the first h in 1..HORIZON at which
      |dp + h dv| > r, else HORIZON + 1; the persistent graph of a connected block drops the edges with lifetime <= HORIZON,
      then puts back, best predicted lifetime first and all ties at once, removed edges joining a piece with fewer than L
      UAVs or failing Lemma 1 to another piece, until no such piece is left (Q40 local restore; edges inside one piece are
      never put back). Blocks below L or failing Lemma 1 keep their edges.
  L2  start: r0.start on the persistent graph of the whole snapshot; a block whose B3E+ start fails on a piece of a cut
      block is clustered again on its actual edges (q40lib.start_arm).
  L3  repair: the region's induced graph is replaced by its persistent graph (multisite_q41 falls back to the actual
      induced graph when no legal proposal comes back).
Only the input graph changes. Every legality test of the controller stays on the actual communication graph.
"""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import traces as T
import r0 as Legacy

HORIZON = 10


def lifetimes(P, t, r, a, horizon=HORIZON):
    """int matrix: predicted lifetime of each edge of a (1..horizon, horizon+1 = no break predicted), 0 off the edges.
    horizon = 0 predicts no break at all (check C3: the life arm must then equal G bit for bit)."""
    v = P[t] - P[t - 1]; dp = P[t][:, None] - P[t][None]; dv = v[:, None] - v[None]
    ell = np.full(a.shape, horizon + 1, np.int16)
    for h in range(horizon, 0, -1):
        broken = ((dp + h * dv) ** 2).sum(-1) > r * r
        ell[broken] = h
    ell[~a] = 0
    return ell


def _pieces(sub, L, U):
    """Piece label of each UAV, mask of UAVs in pieces with fewer than L UAVs or failing Lemma 1, number of pieces."""
    n, lab = connected_components(csr_matrix(sub), directed=False)
    sizes = np.bincount(lab, minlength=n)
    bad = np.array([c < L or not T.lemma1_ok(int(c), L, U) for c in sizes])
    return lab, bad[lab], int(n)


def block_graph(a, ell, idx, L, U, horizon=HORIZON):
    """Persistent graph of one actual block (indices idx) after the local restore, its record and its cut edges
    (global index pairs, i < j). q40lib.block_graph, arm 'life'."""
    sub0 = a[np.ix_(idx, idx)]; iu = np.argwhere(np.triu(sub0, 1)); i, j = iu[:, 0], iu[:, 1]
    life = ell[np.ix_(idx, idx)][i, j]
    cut = life <= horizon; m = int(cut.sum())
    score = life.astype(float)                                         # restore longest predicted lifetime first
    rounds = restored = 0; touched = np.zeros(len(idx), bool)
    while True:
        sub = sub0.copy(); sub[i[cut], j[cut]] = False; sub[j[cut], i[cut]] = False
        lab, bad, npieces = _pieces(sub, L, U)
        if not bad.any(): break
        cand = cut & (bad[i] | bad[j]) & (lab[i] != lab[j])
        assert cand.any(), 'a bad piece without a cut edge to another piece'
        best = score[cand].max(); back = cand & (score == best)
        cut &= ~back; restored += int(back.sum()); rounds += 1; touched |= bad
    gi, gj = idx[i[cut]], idx[j[cut]]
    edges = sorted((int(min(p, q)), int(max(p, q))) for p, q in zip(gi, gj))
    rec = dict(size=len(idx), edges=len(iu), removed=m, restored=restored, restore_rounds=rounds, uavs_restored=int(touched.sum()),
               pieces=npieces)
    return sub, rec, edges


def mixed_graph(a, ell, L, U, horizon=HORIZON):
    """Persistent graph of a snapshot (or of a region's induced graph): every kept actual block replaced by its block
    graph. Returns (a_mix, block records, kept blocks, cut edges). q40lib.mixed_graph, arm 'life'."""
    a_mix = a.copy(); recs = []; cut = []
    keep, _ = Legacy.blocks(a, L, U)
    for bi, c in enumerate(keep):
        idx = np.asarray(c)
        sub, rec, edges = block_graph(a, ell, idx, L, U, horizon)
        a_mix[np.ix_(idx, idx)] = sub; cut += edges
        recs.append(dict(rec, block=bi))
    assert not (a_mix & ~a).any(), 'persistent graph not inside the actual graph'
    return a_mix, recs, keep, cut


def piece_alloc(a_mix, xy, L, U, H):
    """The (members, k) list r0.start uses for a_mix: same calls in the same order, so that per_block[b] of its info
    belongs to alloc[b]. q40lib.piece_alloc."""
    keep, _ = Legacy.blocks(a_mix, L, U)
    if not keep: return [], None
    union = sorted(v for c in keep for v in c)
    K, _, _ = Legacy.k_of([len(c) for c in keep], L, U)
    alloc = Legacy.bp.Problem(a_mix[np.ix_(union, union)], xy[union], L, U, H, K).component_counts()
    return [([union[i] for i in members], k) for members, k in alloc], K


def redo_block(a, xy, L, U, H, N_unit, unit_id, ns, caps, glob, k, T_b, bi):
    """r0.start_block on one actual block with its actual edges (k clusters, count budget T_b). Returns (groups, info).
    q40lib.redo_block with Legacy.start_block (T_b) in place of tree_r0.start_block (G_b)."""
    sub = a[np.ix_(glob, glob)]
    if k == 1:
        c = Legacy.bp.Problem(sub, xy[glob], L, U, H, 1).center(list(range(len(glob))))
        return ([(sorted(glob), glob[c[1]])] if c is not None else []), dict(status='ok' if c is not None else 'k1_no_center', k=1, T_b=T_b)
    name = f'{unit_id}-redo{bi}'; seed = Legacy.seed_of(ns, unit_id, 'R0', 'redo', bi)
    best, info = Legacy.start_block(sub, xy[glob], L, U, H, N_unit, name, seed, k, caps, T_b)
    groups = [([glob[v] for v in cl['members']], glob[cl['head']]) for cl in best] if best is not None else []
    return groups, dict(status=info['status'], k=k, T_b=T_b)


def start_life(a, xy, ell, L, U, H, N_unit, unit_id, ns, caps, horizon=HORIZON):
    """L2: r0.start on the persistent graph, then the per-block redo (q40lib.start_arm, arm 'life'). Returns (groups,
    heads, info, a_mix)."""
    a_mix, recs, keep, cut = mixed_graph(a, ell, L, U, horizon)
    out = Legacy.start(a_mix, xy, L, U, H, N_unit, unit_id, ns, caps)
    groups = [(sorted(g), h) for g, h in out['groups']]; redo = []
    per = out['info'].get('per_block', [])
    if any(x['status'] != 'ok' for x in per):
        alloc, K = piece_alloc(a_mix, xy, L, U, H)
        assert [len(m) for m, _ in alloc] == [x['size'] for x in per] and [k for _, k in alloc] == [x['k'] for x in per]
        block_of = {v: bi for bi, c in enumerate(keep) for v in c}
        failed = {block_of[alloc[b][0][0]] for b, x in enumerate(per) if x['status'] != 'ok'}
        failed = {bi for bi in failed if recs[bi]['removed'] > recs[bi]['restored']}      # a block with no cut edge is as G
        for bi in sorted(failed):
            members = set(keep[bi])
            pieces = [b for b, (m, _) in enumerate(alloc) if m[0] in members]
            k = sum(alloc[b][1] for b in pieces)
            T_b = sum(per[b].get('T_b', caps['T'] if len(alloc) == 1 else int(math.floor(caps['T'] * per[b]['k'] / K))) for b in pieces)
            groups = [(g, h) for g, h in groups if g[0] not in members]
            ng, rinfo = redo_block(a, xy, L, U, H, N_unit, unit_id, ns, caps, sorted(members), k, T_b, bi)
            groups += [(sorted(g), h) for g, h in ng]
            redo.append(dict(rinfo, block=bi, size=len(members), pieces=len(pieces), first_status=[per[b]['status'] for b in pieces]))
            a_mix[np.ix_(keep[bi], keep[bi])] = a[np.ix_(keep[bi], keep[bi])]
    gs = [g for g, _ in groups]; heads = [h for _, h in groups]
    n_reelect = Legacy.reelect(a, L, U, H, gs, heads)              # on the actual graph (no change when legal on a_mix)
    info = dict(blocks=recs, cut_edges=len(cut), removed=sum(r['removed'] for r in recs), restored=sum(r['restored'] for r in recs),
                redo=redo, reelect_after=n_reelect, start=out['info'], block_status=[x['status'] for x in per])
    return gs, heads, info, a_mix


def region_graph(a_sub, ell_sub, L, U, horizon=HORIZON):
    """L3: persistent graph of one repair region's induced graph (its blocks pass Lemma 1: zone_screen). Returns
    (a_life, record)."""
    a_life, recs, _, cut = mixed_graph(a_sub, ell_sub, L, U, horizon)
    rec = dict(edges=int(np.triu(a_sub, 1).sum()), removed=sum(r['removed'] for r in recs), restored=sum(r['restored'] for r in recs),
               cut=len(cut), blocks=len(recs))
    return a_life, rec

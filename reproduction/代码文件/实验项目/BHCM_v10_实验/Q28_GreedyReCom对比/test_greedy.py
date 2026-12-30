"""Q28 pre-run checks of the Greedy ReCom port against the author code's behaviour (plan section 5, item 2), on the Q25
smoke instances (N = 100 / 200). run_all() returns a dict with all_pass; also runnable on its own:
  .venv/Scripts/python.exe -X utf8 Q28_GreedyReCom对比/test_greedy.py

  T1 all cuts      bipartition_all returns every cut edge of the tree whose two sides pass L/U and H (brute force over the
                   tree's edges), not one random cut (bipartition_tree_greedy returns [c.subset for c in possible_cuts])
  T2 attempt cap   with no balanced cut possible, exactly 250 trees are drawn and None is returned
  T3 never worse   along a 3 s run every move keeps J or lowers it, the kept J equals the recomputed J, and K stays K*
  T4 num_trees     each completed move used exactly num_trees successful proposals
  T5 ties          an equal-improvement candidate replaces the kept one about half of the time (|swaps - ties/2| within
                   3 standard deviations), checked over all ties of the T3 runs
"""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location('q25run_t', ROOT / 'Q25_静态分簇30秒对比确认' / 'run.py')
Q25 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(Q25)
R, bp = Q25.R, Q25.bp
import greedy_recom as GR


def smoke_rows():
    return [r for r in Q25.rows_of('smoke') if r['N'] in (100, 200) and not r['ruled_out']]


def tree_edges(adj):
    return {(min(u, w), max(u, w)) for u in adj for w in adj[u]}


def brute_cuts(prob, adj, nodes, L, U):
    out = set()
    for u, w in tree_edges(adj):
        side = {u}; st = [u]
        while st:
            x = st.pop()
            for y in adj[x]:
                if (x, y) in ((u, w), (w, u)): continue
                if y not in side: side.add(y); st.append(y)
        rest = set(nodes) - side
        if L <= len(side) <= U and L <= len(rest) <= U and prob.center(sorted(side)) is not None and prob.center(sorted(rest)) is not None:
            out.add(frozenset((frozenset(side), frozenset(rest))))
    return out


def t1_all_cuts(row, trees=40):
    data = R.load(row); prob = R.problem(data, row); g = GR.GreedyReCom(prob, None, 1, 60.)
    parts = g.initial(); res = []
    owner = {v: k for k, m in enumerate(parts) for v in m}; nonempty = 0
    pairs = sorted({tuple(sorted((owner[u], owner[w]))) for u in range(prob.n) for w in prob.nb[u] if owner[u] != owner[w]})[:5]
    for i, j in pairs:
        nodes = parts[i] + parts[j]
        for _ in range(trees // 5):
            adj = g.tree(nodes); got = g.cuts(adj, nodes, False, prob.L, prob.U)
            got = {frozenset((frozenset(c), frozenset(set(nodes) - set(c)))) for _, c in got}
            ref = brute_cuts(prob, adj, nodes, prob.L, prob.U); res.append(got == ref); nonempty += bool(ref)
    return dict(id=row['id'], trees=len(res), same=all(res) and nonempty > 0, n_same=sum(res), trees_with_cuts=nonempty)


def t2_attempt_cap(row):
    data = R.load(row); prob = R.problem(data, row); g = GR.GreedyReCom(prob, None, 2, 60.)
    nodes = list(prob.bfs(0))[:prob.L + 1]                         # a BFS prefix: connected
    assert len(nodes) == prob.L + 1 and prob.connected(nodes)
    bp.reset_work(); out = g.bipartition_all(nodes)              # L+1 nodes cannot give two parts of size >= L
    return dict(id=row['id'], nodes=len(nodes), returned_none=out is None, trees_drawn=bp.WORK['trees'], same=out is None and bp.WORK['trees'] == 250)


class Checked(GR.GreedyReCom):
    def step(self, parts, cost, J):
        r = super().step(parts, cost, J)
        if r is not None:
            p2, c2, J2 = r
            self.log.append((J, J2, len(p2), sum(self.p.center(m)[0] for m in p2), sorted(v for m in p2 for v in m) == list(range(self.p.n))))
        return r


def t3_t4_run(row, seconds=3.):
    data = R.load(row); prob = R.problem(data, row); g = Checked(prob, None, Q25.gseed(row['graph'] + '-Gtest', 'algorithm'), seconds); g.log = []
    g.run(); st = g.stats
    never_worse = all(b <= a for a, b, *_ in g.log); j_ok = all(b == rec for a, b, k, rec, cov in g.log); k_ok = all(k == prob.K for a, b, k, rec, cov in g.log)
    cover = all(cov for *_, cov in g.log)
    good = st['proposals'] - st['proposal_retries']
    t4 = g.num_trees * st['moves'] <= good <= g.num_trees * (st['moves'] + 1)
    return dict(id=row['id'], moves=st['moves'], never_worse=never_worse and st['worse_accepted'] == 0, J_recomputed=j_ok, K_fixed=k_ok, cover=cover,
                start_J=g.log[0][0] if g.log else None, end_J=g.log[-1][1] if g.log else None, proposals_ok=t4, ties=st['ties'], tie_swaps=st['tie_swaps'],
                zero_moves=st['zero_moves'], no_candidate_moves=st['no_candidate_moves'])


def run_all():
    rows = smoke_rows(); out = dict(t1=[t1_all_cuts(r) for r in rows], t2=[t2_attempt_cap(r) for r in rows[:2]], t3=[t3_t4_run(r) for r in rows])
    ties = sum(x['ties'] for x in out['t3']); swaps = sum(x['tie_swaps'] for x in out['t3'])
    out['t5'] = dict(ties=ties, swaps=swaps, share=swaps / ties if ties else None, same=ties >= 20 and abs(swaps - ties / 2) <= 3 * math.sqrt(ties / 4))
    out['all_pass'] = (all(x['same'] for x in out['t1']) and all(x['same'] for x in out['t2']) and out['t5']['same']
                       and all(x['never_worse'] and x['J_recomputed'] and x['K_fixed'] and x['cover'] and x['proposals_ok'] and x['moves'] > 0 for x in out['t3']))
    return out


if __name__ == '__main__':
    r = run_all(); print(json.dumps(r, indent=1)); print('ALL PASS' if r['all_pass'] else 'FAILED')

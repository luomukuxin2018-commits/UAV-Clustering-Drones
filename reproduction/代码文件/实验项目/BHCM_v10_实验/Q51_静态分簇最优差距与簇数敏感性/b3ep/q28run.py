"""Text copy from Q28_GreedyReCom对比/run.py. Nodes unchanged; imports relocated."""
from . import q25run as Q25
from . import q21run as R
from . import q20lib as q
from bhcm import baselines_partition as bp
import greedy_recom as GR


READ = (1., 5., 10., 30.)


SAVE_T = 30.


BUDGET = 30.


G_PARAMS = dict(GR.G_DEFAULT)


def g_seed(row): return Q25.gseed(f"{row['graph']}-G", 'algorithm') % 2147483648


def arm_g(data, row):
    """Q25 arm_opp with Greedy ReCom in place of a bp method: native readings at 1/5/10/30 s, the 30 s partition kept."""
    bp.reset_work(); prob = R.problem(data, row); seed = g_seed(row); c0 = q.cpu()
    r = GR.greedy_recom(prob, G_PARAMS, seed, BUDGET); used = q.cpu() - c0; tr = r.track; a = data['adjacency']
    out = dict(arm='G', method='GreedyReCom', budget=BUDGET, params=dict(G_PARAMS), seed=seed, cpu_s=used, stats=r.stats,
               work=dict(bp.WORK), timeline=tr.summary(), readings=[])
    for t in READ:
        kind, rec = tr.at(t); lg = rec if kind == 'legal' else None; ms = R.misses_of(tr, t) if lg is None else []
        nat, part = Q25.native(a, row, lg, ms); out['readings'].append(dict(t_read=t, native=nat))
        if t == SAVE_T:
            out['saved30'] = dict(t_read=t, legal=False) if part is None else dict(t_read=t, legal=True, K=nat['K'], J=nat['J'], t_state=nat['t'], clusters=Q25.compact(part))
    return out

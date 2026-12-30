"""Text copy from Q24_静态分簇改进再确认/run.py. Nodes unchanged; imports relocated."""
from . import q23run as Q23
from . import q22run as Q22
from . import step5 as S5
from . import ils as S
from . import c2_pairs as C2
from . import q20lib as q


READ = (1., 5., 10., 30.)


BUDGET = 30.


def arm_b3ep(data, row):
    """Q23 start 'W1a' + Q23 search rule 'W2-2' with the pruned re-split; readings at total CPU since the cuts began."""
    C2.tree_best = Q23.tree_best_pruned
    c0 = q.cpu(); sp = Q23.start(data, row, 'W1a')
    out = dict(arm='B3E+', start=dict(cpu_s=sp['cpu_s'], first=sp['first'], final=sp['final'], fallback=sp['fallback']))
    if not sp['final']['legal']:
        out.update(final=sp['final'], readings=[dict(t_read=t, legal=False, Kstar_hit=False, K=None, J=None, hbar=None) for t in READ], cpu_s=q.cpu() - c0)
        return out
    rec = Q23.search(data, row, sp, 'W2-2'); rec.pop('best')
    out.update(final=rec['final'], readings=Q23.readings(rec, row), cpu_s=q.cpu() - c0,
               search={k: rec[k] for k in ('shakes', 'kept', 'shake_failed', 'tree_calls', 'big_calls', 'equal_moves', 'hbar_local', 't_local', 'arm_cpu_s')},
               timeline=rec['timeline'])
    return out

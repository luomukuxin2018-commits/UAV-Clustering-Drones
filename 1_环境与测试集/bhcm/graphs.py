"""Frozen S-160 graph recipe and independent seed/certificate audit."""
from .io import ROOT
from .vendor import graphs as legacy

legacy.SEED_CSV = ROOT / 'reference/static_seed_identities.csv'
all_graphs = legacy.all_graphs
certified_infeasible = legacy.certified_infeasible
components = legacy.components

def preflight():
    count, bad = legacy.check_seed_csv()
    graphs = list(all_graphs())
    inf = sum(certified_infeasible(g['adjacency']) for g in graphs)
    out = {'seed_rows': count, 'seed_mismatches': bad, 'graphs': len(graphs), 'infeasible_C1': inf,
           'passed': count == 160 and bad == 0 and len(graphs) == 160 and inf == 58}
    if not out['passed']:
        raise RuntimeError(f'S-160 preflight failed: {out}')
    return out

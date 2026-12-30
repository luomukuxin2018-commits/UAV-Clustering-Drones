"""Text copy from Q21_同类约束分簇对比/改进试验_开发集/step5.py (top-level nodes: c1_start, shake). Only the edits listed in EDITS.md differ."""
import numpy as np
from bhcm.vendor.validation import validate_partition
from . import c1 as C1
from . import improve4 as I4
from . import ils as S
R, q, lib = I4.R, I4.q, I4.lib


def c1_start(data, row):
    """c1.arm 'C1b' up to the start of the search: dict(partition, final, cpu_s, first)."""
    a = data['adjacency']; c0 = q.cpu()
    ms, first = C1.cuts_with_hook(data, row, stop_at_first=True)
    if first.get('partition') is not None:
        part = first['partition']
        if first['source'] == 'cut':
            m = R.metrics(a, part, row); part = R.s1_polish(data, row, part, m['J'])['partition']
    else:
        part = C1.finish_i1i2(data, row, ms)
    return dict(partition=part, final=R.metrics(a, part, row), cpu_s=q.cpu() - c0,
                first={k: v for k, v in first.items() if k != 'partition'})


def shake(arm, rng, n, top):
    """ils.shake with n pairs; top: the first cluster of each pair from the half with the largest average hops."""
    adj = I4._cluster_adjacency(arm.a, arm.part); used = set(); changed = 0; out = []
    order = [int(i) for i in rng.permutation(arm.K)]
    if top:
        avg = [lib.center(arm.nb, c['members'], arm.H)[0] / len(c['members']) for c in arm.part]
        hi = set(sorted(range(arm.K), key=lambda i: (-avg[i], i))[:(arm.K + 1) // 2]); order = [i for i in order if i in hi]
    for i in order:
        if i in used: continue
        js = [j for j in adj[i] if j not in used]
        if not js: continue
        j = int(rng.choice(js)); cut = S.random_cut(arm.nb, arm.part[i]['members'] + arm.part[j]['members'], arm.L, arm.U, arm.H, rng)
        if cut is None: continue
        used.update((i, j)); out += cut; changed += 1
        if changed == n: break
    if not changed: return False
    cand = [c for k, c in enumerate(arm.part) if k not in used] + out
    v = validate_partition(arm.a, cand, arm.L, arm.U, arm.H)
    assert v.valid and len(cand) == arm.K, (arm.row['id'], 'shake', v.errors)
    arm.part = cand; arm.J = int(v.distance_sum)
    return True

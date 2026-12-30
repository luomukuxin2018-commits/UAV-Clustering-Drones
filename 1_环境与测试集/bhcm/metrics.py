"""Deployment metrics; validator is the common final authority."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .vendor.maint import Checker, bits, members
from .vendor.validation import validate_partition

def partition(groups, heads):
    return [{'members': list(map(int, g)), 'head': int(h)} for g, h in zip(groups, heads)]

def validate(a, groups, heads, L=8, U=12, H=3):
    return validate_partition(a, partition(groups, heads), L, U, H)

def migration(old, new, n):
    ov = np.array([[len(set(g) & set(h)) for h in new] for g in old], dtype=int)
    if not ov.size:
        return n
    r, c = linear_sum_assignment(-ov)
    return int(n - ov[r, c].sum())

def unreachable(chk, groups, heads, H=3):
    total = 0
    for g, h in zip(groups, heads):
        mask = bits(g)
        reached = front = 1 << h
        for _ in range(H):
            nxt = 0
            for v in members(front):
                nxt |= chk.nb[v]
            front = nxt & mask & ~reached
            reached |= front
        total += (mask & ~reached).bit_count()
    return total

def fragility(a, groups):
    """Number of cluster edges whose deletion removes every legal head."""
    total = 0
    for group in groups:
        g = list(group)
        sub = a[np.ix_(g, g)].copy()
        mask = (1 << len(g)) - 1
        for i, j in zip(*np.where(np.triu(sub, 1))):
            sub[i, j] = sub[j, i] = False
            chk = Checker(sub)
            total += not any(chk.ecc(mask, h) <= 3 for h in range(len(g)))
            sub[i, j] = sub[j, i] = True
    return int(total)

def zones(a, groups, bad):
    sets = [set(g) for g in groups]
    neighbors = {i: {j for j in range(len(groups)) if i != j and a[np.ix_(groups[i], groups[j])].any()} for i in range(len(groups))}
    selected = set(bad)
    for i in bad:
        selected.update(neighbors[i])
    unseen, out = set(selected), []
    while unseen:
        seed = min(unseen)
        comp, stack = set(), [seed]
        while stack:
            i = stack.pop()
            if i in comp:
                continue
            comp.add(i)
            stack.extend((neighbors[i] & selected) - comp)
        out.append(sorted(comp))
        unseen -= comp
    return out

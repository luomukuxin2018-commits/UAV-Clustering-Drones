# Source: 代码文件/实验项目/INITIAL_metrics_repro_20261007/algorithms/primitives.py
# Original SHA-256: 3f3b1e4c42bd0033a0a7c4b483d224dde07cbbde45e55240abdc33a68618e551
# Relocation only: imports made relative; source remains read-only.
"""Algorithm-only primitives. Independent validator imports none of these."""
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array

@dataclass(frozen=True)
class Candidate:
    members: tuple[int,...]
    head: int
    distance_sum: int


def induced_distances(adjacency,members,head):
    allowed=set(members)
    if head not in allowed:return None
    distances={head:0};front=[head]
    while front:
        next_front=[]
        for v in front:
            for w in np.flatnonzero(adjacency[v]):
                w=int(w)
                if w in allowed and w not in distances:
                    distances[w]=distances[v]+1;next_front.append(w)
        front=next_front
    return distances if len(distances)==len(allowed) else None


def best_head(adjacency,members,H):
    """Minimize induced hop sum; deterministic head-ID tie break."""
    options=[]
    for head in sorted(members):
        distances=induced_distances(adjacency,members,head)
        if distances is not None and max(distances.values()) <= H:
            options.append((sum(distances.values()),int(head)))
    if not options:return None
    cost,head=min(options)
    return Candidate(tuple(sorted(members)),head,cost)


def exact_cover_fixed_k(n,candidates,k,deadline):
    """Restricted candidate exact cover with integer distance-sum objective.

    Optimality refers only to supplied candidate pool. Feasible solver incumbents
    may be returned under timeout, never presented as proven global optima.
    Caller owns deadline, independent validation, and strict-improvement gate.
    """
    if deadline <= time.perf_counter():return {'status':'timeout','partition':None}
    if not candidates:return {'status':'infeasible','partition':None}
    rows=[];cols=[]
    for j,c in enumerate(candidates):
        rows.extend(c.members);cols.extend([j]*len(c.members));rows.append(n);cols.append(j)
    matrix=csc_array((np.ones(len(rows)),(np.array(rows,dtype=np.int32),np.array(cols,dtype=np.int32))),shape=(n+1,len(candidates)))
    rhs=np.r_[np.ones(n),k]
    result=milp(np.array([c.distance_sum for c in candidates],float),integrality=np.ones(len(candidates)),bounds=Bounds(0,1),constraints=LinearConstraint(matrix,rhs,rhs),options={'time_limit':max(0.001,deadline-time.perf_counter()),'mip_rel_gap':0.0})
    if result.x is None:return {'status':'timeout' if result.status==1 else 'infeasible' if result.status==2 else 'solver_error','partition':None,'solver_status':int(result.status)}
    # Integral extraction is checked in the constraint matrix before use.
    rounded=np.rint(result.x)
    if np.max(np.abs(result.x-rounded)) > 1e-6 or not np.array_equal(matrix@rounded,rhs):
        return {'status':'invalid_solver_incumbent','partition':None,'solver_status':int(result.status)}
    chosen=[c for c,x in zip(candidates,rounded) if x==1]
    return {'status':'optimal' if result.status==0 else 'feasible_incumbent','partition':[{'head':c.head,'members':list(c.members)} for c in chosen],'distance_sum':sum(c.distance_sum for c in chosen),'solver_status':int(result.status)}

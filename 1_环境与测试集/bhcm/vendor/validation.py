# Source: 代码文件/实验项目/INITIAL_metrics_repro_20261007/algorithms/validation.py
# Original SHA-256: 4a17f880d6a9aeb27d6b7dfe43e9889d645cecfb3065ccb60d0d54f1c5b81a1d
# Relocation only: imports made relative; source remains read-only.
"""Independent output validator. Never used by construction or oracle search.

Distances are unweighted hops in each cluster's *induced* physical graph.
Rejected and timed-out outputs deliberately have no reported quality.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: tuple[str, ...]
    K: int
    distance_sum: int | None
    D_CH: float | None


def validate_partition(adjacency, partition, L, U, H, target_k=None, status='success'):
    errors = []
    a = np.asarray(adjacency)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return ValidationResult(False, ('physical graph must be square',), 0, None, None)
    n = len(a)
    if not np.array_equal(a, a.T) or np.any(np.diag(a)) or not np.isin(a, [0, 1]).all():
        errors.append('physical graph must be simple undirected binary adjacency')
    if not all(type(v) is int for v in (L,U,H)) or not (1 <= L <= U and H >= 0):
        return ValidationResult(False, tuple(errors + ['invalid L/U/H']), 0, None, None)
    if status != 'success':
        errors.append('output status is not success')
    if not isinstance(partition, (list, tuple)):
        return ValidationResult(False, tuple(errors + ['partition must be a list or tuple']), 0, None, None)
    k = len(partition)
    if not math.ceil(n/U) <= k <= n//L:
        errors.append('K outside size feasibility interval')
    if target_k is not None and k != target_k:
        errors.append('K differs from targetK')
    seen = []
    total = 0
    for i, cluster in enumerate(partition):
        if not isinstance(cluster, dict):
            errors.append(f'cluster {i}: malformed cluster'); continue
        members, head = cluster.get('members'), cluster.get('head')
        if not isinstance(members, (list, tuple)) or any(type(v) is not int or not 0 <= v < n for v in members):
            errors.append(f'cluster {i}: invalid members'); continue
        seen.extend(members)
        if len(set(members)) != len(members): errors.append(f'cluster {i}: duplicate member')
        if not L <= len(members) <= U: errors.append(f'cluster {i}: size outside bounds')
        if type(head) is not int or head not in members:
            errors.append(f'cluster {i}: head is not a member'); continue
        allowed = set(members)
        distances = {head: 0}
        queue = deque([head])
        while queue:
            v = queue.popleft()
            for w in allowed:
                if a[v, w] and w not in distances:
                    distances[w] = distances[v] + 1
                    queue.append(w)
        if len(distances) != len(allowed): errors.append(f'cluster {i}: disconnected induced graph')
        if max(distances.values()) > H: errors.append(f'cluster {i}: head radius exceeds H')
        total += sum(distances.values())
    if len(seen) != len(set(seen)): errors.append('clusters overlap or contain duplicate members')
    if set(seen) != set(range(n)): errors.append('partition does not cover physical graph')
    if errors: return ValidationResult(False, tuple(errors), k, None, None)
    # N=K is feasible for singleton clusters but D_CH has a zero denominator.
    return ValidationResult(True, (), k, total, total/(n-k) if n != k else None)

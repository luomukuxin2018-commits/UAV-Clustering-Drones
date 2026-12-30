"""Q67 original-library setup; no experiment driver imports, no output of individual readings.

Static setup uses Q51 b3ep and only replaces a4_improve's scheduler with the
Q64 count scheduler. Each process loads one b3ep package.
"""
import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATHS = {n: next(ROOT.glob(f'Q{n}_*')) for n in (50, 51, 53, 60, 64)}


def setup(batch):
    number = 51 if batch.startswith('S') else 50 if batch == 'D3' else 64
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(PATHS[number]))
    from b3ep import c1, step5, a4_improve, q23run, q21run, alg1_a4
    if batch.startswith('S'):
        # Copied Q64/b3ep/a4_improve.py:68-116, in the Q51 module namespace.
        source = (HERE / 'count_scheduler.py').read_text(encoding='utf-8')
        exec(compile(source, str(HERE / 'count_scheduler.py'), 'exec'), a4_improve.__dict__)
        cfg = json.loads((PATHS[53] / 'config.json').read_text(encoding='utf-8'))
        # Q53/q53run.py:27-30. Read the referenced calibration; do not guess n_a.
        alg1_a4.A4_ATTEMPTS[500] = json.loads((ROOT / cfg['a4cal_source']).read_text(encoding='utf-8'))['a4_attempts']
    return c1, step5, a4_improve, q23run, q21run


def search_start_only(data, row, sp, rule, call_cap, m_cap):
    """Q67 plan 4: r0.start_block consumes these Q23.search fields; keep the starting partition."""
    return dict(best=sp['partition'], final=sp['final'], arm_cpu_s=0,
                shakes=0, kept=0, shake_failed=0, tree_calls=0, big_calls=0,
                equal_moves=0, hbar_local=sp['final']['hbar'], stop='q67_stage1_only',
                no_improve_run=0, timeline=[])


def static_data(row, number):
    """Q51/b3ep/q21run.py:71-77: archived input path, identical constraints."""
    import numpy as np
    with np.load(PATHS[number] / 'server_pull/all/inputs/test' / Path(row['path']).name,
                 allow_pickle=False) as z:
        xy, a = z['positions'], z['adjacency']
    n = len(a)
    return dict(adjacency=a, positions=xy, constraints=dict(
        L=row['L'], U=row['U'], H=row['H'], Kmin=math.ceil(n / row['U']),
        Kmax=n // row['L'], Kstar=row['Kstar']))

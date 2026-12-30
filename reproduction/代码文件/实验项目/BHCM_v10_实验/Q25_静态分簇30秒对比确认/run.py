"""Q25 test fixture loader for the Q28 implementation checks.

The loader and problem constructor come from Q21. The namespace here is
fixed to the one Q25 passes to the Q21 seed function for the smoke tests.
"""
from pathlib import Path
import hashlib, json, math
from types import SimpleNamespace
import numpy as np
from bhcm import baselines_partition as bp
from bhcm.io import sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS_SEED = 'bhcm-q25-static-30s-20261026'


def rows_of(split):
    if split != "smoke":
        raise ValueError("This support module only ships the smoke fixtures.")
    return json.loads((HERE / "inputs_manifest_smoke.json").read_text(encoding="utf-8"))["rows"]


def load(row):
    p = ROOT / row['path']
    if sha(p) != row['sha256']: raise RuntimeError('input changed: ' + row['id'])
    with np.load(p, allow_pickle=False) as z: xy, a = z['positions'], z['adjacency']
    N = len(a); assert N == row['N']
    c = dict(L=row['L'], U=row['U'], H=row['H'], Kmin=math.ceil(N / row['U']), Kmax=N // row['L'], Kstar=row['Kstar'])
    return dict(adjacency=a, positions=xy, constraints=c)


def problem(data, row):
    return bp.Problem(data['adjacency'], data['positions'], row['L'], row['U'], row['H'], row['Kstar'])


def gseed(iid, domain):
    return int.from_bytes(hashlib.sha256(json.dumps([NS_SEED, iid, domain], separators=(',', ':')).encode()).digest()[:8], 'big')


R = SimpleNamespace(load=load, problem=problem)

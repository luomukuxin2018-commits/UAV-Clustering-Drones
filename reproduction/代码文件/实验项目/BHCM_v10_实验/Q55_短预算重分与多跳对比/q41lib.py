"""Q41 shared helpers (paths, config, units, traces, clocks, JSON): Q38 q38lib.py (SHA-256 b8be736a...) copied as text;
changes: the units are the Q41 development traces (this folder's manifest, namespace bhcm-q41-dev-20261031, three
mobilities), the trial group is the plan's 8 units, gamma has an M3 entry, no B3E+ price constants (arm P is not run).
Definitions only, no side effect on import."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
import gzip, hashlib, json, math, platform, sys
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import traces as T
import r0 as R0m
from bhcm.det.clock import Clock, CostModel

CONFIG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
MANIFEST = HERE / 'traces_manifest_test.json'
NAMESPACE = 'bhcm-q50-test-20261103'
MANIFEST_SHA256 = (HERE / 'manifest_sha256.txt').read_text(encoding='utf-8').strip()
if os.environ.get('Q55_BATCH') == 'dev':
    MANIFEST = ROOT / CONFIG['dev']['manifest']
    NAMESPACE = CONFIG['dev']['namespace']
    MANIFEST_SHA256 = CONFIG['dev']['manifest_sha256']
RAW = HERE / 'raw'


def price_file(L=None, U=None, H=None):
    """Unit-price file (plan section 2.3). config q12_constants is one path, or a map 'L5U10H2' -> path (Q42 writes one file
    per constraint set); paths relative to BHCM_v10_实验. When q12_constants_sha256 is set (same shape), the file must match
    it: the formal run locks path and hash before it starts (review 04 M2)."""
    q, lock = CONFIG['q12_constants'], CONFIG.get('q12_constants_sha256')
    key = f'L{L}U{U}H{H}'
    p = ROOT / (q[key] if isinstance(q, dict) else q)
    want = lock[key] if isinstance(lock, dict) else lock
    if want is not None and sha(p) != want: raise RuntimeError(f'price file {p} does not match the locked SHA-256')
    return p


Q12_CONST = ROOT / CONFIG['q12_constants'] if isinstance(CONFIG['q12_constants'], str) else None   # single-file form (checks)
HOST = platform.node()


def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(msg):
    with (HERE / 'run_log.md').open('a', encoding='utf-8') as f: f.write(f'- {now()} {msg}\n')


def fix(x):
    if isinstance(x, float) and not math.isfinite(x): return str(x)
    if isinstance(x, dict): return {str(k): fix(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [fix(v) for v in x]
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return fix(float(x))
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, np.ndarray): return fix(x.tolist())
    return x


def jdump(path, obj, gz=False):
    text = json.dumps(fix(obj), ensure_ascii=False, indent=None if gz else 1, allow_nan=False, sort_keys=False)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if gz: path.write_bytes(gzip.compress(text.encode('utf-8'), mtime=0))
    else: path.write_text(text + '\n', encoding='utf-8')


def jload(path):
    path = Path(path)
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return json.loads(raw.decode('utf-8'))


# ---------------------------------------------------------------------------------------------- units
def manifest():
    assert sha(MANIFEST) == MANIFEST_SHA256
    m = json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert m['namespace'] == NAMESPACE
    return m


def rows(): return manifest()['rows']


def all_units():
    return [f"{r['id']}-L{L}U{U}H{H}" for r in rows() for L, U, H in T.CONSTRAINTS]


def units(group):
    if group in ('formal', 'formal_M1', 'formal_M2', 'dev_select', 'dev_all'):
        rs = [r for r in rows() if not excluded(r)]
        if group in ('dev_select', 'dev_all'): assert NAMESPACE == CONFIG['dev']['namespace']
        if group == 'dev_select': rs = [r for r in rs if r['mobility'] == 'M1' or r['id'].endswith('-i000')]
        if group == 'formal_M1': rs = [r for r in rs if r['mobility'] == 'M1']
        if group == 'formal_M2': rs = [r for r in rs if r['mobility'] == 'M2']
        return [f"{r['id']}-L{L}U{U}H{H}" for r in rs for L, U, H in T.CONSTRAINTS]
    us = CONFIG['groups'][group]
    assert set(us) <= set(all_units())
    return list(us)


def parse_unit(uid):
    tid, cons = uid.rsplit('-L', 1); L, rest = cons.split('U'); U, H = rest.split('H')
    row = next(r for r in rows() if r['id'] == tid)
    return row, int(L), int(U), int(H)


def excluded(row):
    return all(row[k] == v for k, v in CONFIG['excluded'].items())


def load_trace(row):
    p = ROOT / row['path']
    if sha(p) != row['sha256']: raise RuntimeError('trace changed ' + row['id'])
    return T.Trace(p)


def start_caps(N):
    c = CONFIG['start']
    return dict(A1=c['A1'], A2=c['A2'], T=c['T_ref'][str(N)], m=math.inf if c['m'] is None else c['m'])


def unit_seed(uid): return R0m.seed_of(NAMESPACE, uid, CONFIG['seed_tag'])
def gamma_of(row): return CONFIG['gamma'][row['mobility']]


def q12_clock(L=None, U=None, H=None):
    const = json.loads(price_file(L, U, H).read_text(encoding='utf-8'))
    return Clock('det', CostModel(const['form'], const['params']))


def partition_file(path, groups, heads):
    jdump(path, dict(groups=[sorted(int(v) for v in g) for g in groups], heads=[int(h) for h in heads]))

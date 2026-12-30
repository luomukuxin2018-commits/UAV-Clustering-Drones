"""Q64 paths, manifest lock and metadata-only task universe."""
import gzip, hashlib, json, math, platform, sys
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent/'数据'   # [整理] 原为 HERE.parent
sys.path.insert(0,str(HERE.parents[1])); import layout; layout.use('dynamic')   # [整理] 原为把 HERE、ROOT 放进 sys.path
import numpy as np
import traces as T
import r0 as R0m
CONFIG=json.loads((HERE/'config.json').read_bytes())
NAMESPACE=CONFIG['test']['namespace']; MANIFEST=HERE/CONFIG['test']['manifest']
RAW=HERE/'raw'; HOST=platform.node()


def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest_sha(): return (MANIFEST.parent/'manifest_sha256.txt').read_text().strip()
def jload(p):
    p=Path(p)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def fix(x):
    if isinstance(x, float) and not math.isfinite(x): return str(x)
    if isinstance(x, dict): return {str(k): fix(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [fix(v) for v in x]
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return fix(float(x))
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, np.ndarray): return fix(x.tolist())
    return x


def jdump(p,obj,gz=False):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(fix(obj),ensure_ascii=False,indent=None if gz else 1,allow_nan=False)+'\n'
    if gz: p.write_bytes(gzip.compress(data.encode('utf-8'),mtime=0))
    else: p.write_text(data,encoding='utf-8')
def log(msg):
    with (HERE/'run_log.md').open('a',encoding='utf-8') as f: f.write(f'- {now()} {msg}\n')


def metadata_rows():
    return [dict(id=f"test-q64-{mob.lower()}-n{n}-{f}-d{d}-i{b:03d}",N=n,mobility=mob,family=f,target_degree=d,block=b)
            for b in range(3) for mob in ('M1','M2') for n in (100,200,400)
            for f in T.FAMILIES for d in (8,12)]


def excluded(row): return all(row[k]==v for k,v in CONFIG['excluded'].items())
def units():
    return [f"{r['id']}-L{l}U{u}H{h}" for r in metadata_rows() if not excluded(r) for l,u,h in T.CONSTRAINTS]
def unit_meta(uid):
    tid,cons=uid.rsplit('-L',1); l,rest=cons.split('U'); u,h=rest.split('H')
    return next(r for r in metadata_rows() if r['id']==tid),int(l),int(u),int(h)
def manifest():
    assert sha(MANIFEST)==manifest_sha()
    m=jload(MANIFEST); assert m['namespace']==NAMESPACE
    return m
def parse_unit(uid):
    row,l,u,h=unit_meta(uid)
    return next(r for r in manifest()['rows'] if r['id']==row['id']),l,u,h

def load_trace(row):
    p=ROOT/row['path']; assert sha(p)==row['sha256']
    return T.Trace(p)
def start_caps(n):
    c=CONFIG['start']
    return dict(A1=c['A1'],A2=c['A2'],T=c['T_ref'][str(n)],m=c['m'])
def unit_seed(uid): return R0m.seed_of(NAMESPACE,uid,CONFIG['seed_tag'])
def gamma_of(row): return CONFIG['gamma'][row['mobility']]
def partition_file(path,groups,heads):
    jdump(path,dict(groups=[sorted(int(v) for v in g) for g in groups],heads=[int(h) for h in heads]))

def selection_check():
    for c in CONFIG['selections'].values():
        assert sha(HERE/c['path'])==c['sha256']
        assert jload(HERE/c['path'])[c['field']]==c['selected']
    assert CONFIG['arms']['TRrs']==jload(HERE/'selection/q61_config.json')['arms']['TRrs']
    for arm in ('O1s','O2s','O3s','Vs','LRc'):
        assert CONFIG['arms'][arm]==jload(HERE/'selection/q62_config.json')['arms'][arm]

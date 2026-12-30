from pathlib import Path
import time, math, hashlib, json, os, sys, csv, warnings, itertools
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parent
X=ROOT.parent/'代码文件/实验项目/BHCM_v10_实验'
Q=X/'Q64_新测试批_补充对比'; RAW=Q/'server_pull/all/raw/srv_test'
sys.path.insert(0,str(Q))
import q64run as R
import numpy as np, psutil
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def dump(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist(),indent=1),encoding='utf8')
def table(p,rows):
    with (ROOT/p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def uid(row,c):return row['id']+'-L%dU%dH%d'%tuple(c)
manifest=load(Q/'traces_manifest_test.json')
rows=[r for r in manifest['rows'] if not R.excluded(r)]
assert len(rows)==174 and sha(Q/'traces_manifest_test.json')==(Q/'manifest_sha256.txt').read_text().strip()
cons=manifest['constraints']
def trace(r):
    path=Q/'server_pull/all/traces/test'/(r['id']+'.npz')
    assert sha(path)==r['sha256']
    return R.T.Trace(path)
def start(r,c):
    p=RAW/uid(r,c)/'start_GL'
    b=load(p/'start.json');assert b['trace_sha256']==r['sha256'] and b['unit']==uid(r,c)
    assert sha(p/'partition.json')==b['partition_sha256']
    a=load(p/'partition.json')
    return a['groups'],a['heads'],b['wall_s']
def sample():
    cases=[]
    for k,m in enumerate(['M1','M2']):
        for i,n in enumerate((100,200,400)):
            for j,f in enumerate(R.T.FAMILIES):
                d=12 if (j+i+k)%2 or (i==2 and j==4) else 8
                r,=[r for r in rows if r['mobility']==m and r['N']==n and r['family']==f and r['target_degree']==d and r['block']==0]
                cases.append((r,cons[(j+i+k)%3]))
    return cases
if __name__=='__main__':
    print(len(rows),len(sample()),psutil.Process().cpu_affinity())
    r,c=sample()[0];tr=trace(r);print(tr.N,len(start(r,c)[0]))
    dump(ROOT/'sample.json',[uid(r,c) for r,c in sample()])

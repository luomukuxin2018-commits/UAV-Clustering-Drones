"""Fixed-offer diagnostic. Cross the range, panel and recorded bad-edge gates at two times."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
import psutil
from concurrent.futures import ProcessPoolExecutor
def analyze(e):
    u=e['unit'];p=Z/'stress_raw'/u/'input.npz'
    assert digest(p)==e['trace_sha256']
    with np.load(p) as z:
        xy=z['positions'];radius=float(z['radius']);bounds=z['region']
        bad=z['bad_bits']
    tri=np.triu_indices(400,1)
    index=np.zeros((400,400),dtype=np.int32)
    index[tri]=np.arange(79800);index+=index.T
    out=[]
    for run,path in [('main',S/'raw/long'/u/'TRrs_strong.json.gz'),('repeat',S/'diagnostics/raw/long'/u/'TRrs_strict.json.gz')]:
        j=read(path);events=[x for x in j['installs'] if x['kind']=='rebuild' and 301<=x['launch']<x['t']<=900]
        for ev in events:
            groups=[g for d in ev['decisions'] for g,h in d['candidate'] if len(g)>1]
            if not groups:continue
            n=len(groups)
            assert all(8<=len(g)<=12 for g in groups)
            tags=np.zeros((n,12),int);valid=np.zeros((n,12),bool)
            for i,g in enumerate(groups):tags[i,:len(g)]=g;valid[i,:len(g)]=True
            rows,ii,jj=np.where(np.triu(valid[:,:,None]&valid[:,None,:],1))
            v=tags[rows,ii];w=tags[rows,jj]
            inputs=[]
            for t in [ev['launch'],ev['t']]:
                a=xy[t]
                inputs.append((np.linalg.norm(a[v]-a[w],axis=1)<=radius,~blocked(a,bounds,v,w),
                               ~np.unpackbits(bad[t],count=79800).astype(bool)[index[v,w]]))
            losses={}
            for flags in itertools.product([0,1],repeat=3):
                kept=np.logical_and.reduce([inputs[which][d] for d,which in enumerate(flags)])
                adj=np.zeros((n,12,12),bool)
                adj[rows,ii,jj]=adj[rows,jj,ii]=kept
                adj[:,np.arange(12),np.arange(12)]=True
                reach=(adj@adj)@adj
                lost=~np.any(((reach | ~valid[:,None,:]).all(axis=-1)&valid),axis=1)
                losses[flags]=lost
            assert not losses[0,0,0].any()
            fail=np.array([tuple(g) in {tuple(g0) for d in ev['decisions'] for g0,why in d['invalid']} for g in groups])
            assert np.array_equal(losses[1,1,1],fail)
            base=dict(unit=u,history=run,task=ev['task'],launch=ev['launch'],due=ev['t'],clusters=n,unfit=int(fail.sum()),
                      movement_only=int(losses[1,1,0].sum()),badmask_only=int(losses[0,0,1].sum()))
            for i,k in enumerate(['range','panel','badmask']):
                f=[1,1,1];f[i]=0
                remain=losses[tuple(f)]
                base[k+'_alone_prevents']=int((fail&~remain).sum())
                base[k+'_alone_introduces']=int((~fail&remain).sum())
                delta=0
                for perm in itertools.permutations(range(3)):
                    m=[0]*3
                    for idx in perm:
                        before=losses[tuple(m)].sum();m[idx]=1
                        if idx==i:
                            delta+=int(losses[tuple(m)].sum())-int(before)
                            break
                base[k+'_share']=delta/6
            assert abs(sum(base[k+'_share'] for k in ('range','panel','badmask'))-fail.sum())<1e-6
            out.append(base)
    return out
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13])
    out=[]
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(analyze,read(D/'design.json')['cases']):out+=r
    table('edge_gates.csv',out)
    for run in ('main','repeat'):
        q=[r for r in out if r['history']==run]
        print(run,len(q),{k:round(sum(v[k] for v in q),3) for k in list(q[0])[5:]})

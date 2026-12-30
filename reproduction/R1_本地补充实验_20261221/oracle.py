"""Bound the same-tick benefit of optimal re-heading on unchanged rosters using archived served2.
No change to installation/maintenance decisions, no future-state feedback."""
from base import *
from concurrent.futures import ProcessPoolExecutor
arms=['TRrs','LRc','O1s','O2s','O3s','Vs']
def one(r):
    psutil.Process().cpu_affinity([12,13])
    out=[]
    for c in cons:
        u=uid(r,c)
        for a in arms:
            p=RAW/u/(a+'W_r1')
            with np.load(p/'archive.npz') as z:
                ok=np.unpackbits(z['served'][1:],axis=1,count=r['N']).astype(bool)
                opt=np.unpackbits(z['served2'][1:],axis=1,count=r['N']).astype(bool)
                assert not (ok&~opt).any()
            out.append([100*ok.mean(),100*opt.mean()])
    return np.array(out).reshape(3,len(arms),2).mean(0)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:data=np.array(list(ex.map(one,rows)))
    assert data.shape==(174,6,2)
    np.save(ROOT/'oracle_trace.npy',data,allow_pickle=False)
    results=[]
    rng=np.random.default_rng(20261221)
    for m in ['M1','M2']:
        g=[data[[i for i,r in enumerate(rows) if r['mobility']==m and r['N']==n]] for n in [100,200,400]]
        p=np.mean([a.mean(0) for a in g],axis=0)
        b=np.mean([a[rng.integers(len(a),size=(10000,len(a)))].mean(1) for a in g],axis=0)
        for k,arm in enumerate(arms):
            delta=b[:,0,0]-b[:,k,1]
            results.append(dict(motion=m,arm=arm,original=p[k,0],optimal_head=p[k,1],improvement=p[k,1]-p[k,0],TRrs_actual_minus_optimal=p[0,0]-p[k,1],lo=np.quantile(delta,.025),hi=np.quantile(delta,.975)))
    table('oracle_heads.csv',results)

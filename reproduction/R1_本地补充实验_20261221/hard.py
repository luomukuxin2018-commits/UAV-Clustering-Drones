from local import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def hard(k):
    psutil.Process().cpu_affinity([[3,13][k]])
    cases=sorted([r for r in manifest['rows'] if R.excluded(r)],key=lambda r:(r['mobility'],r['block']))
    assert len(cases)==6
    for i in range(k,6,2):
        r=cases[i];p=ROOT/'hard'/r['id']
        tr=trace(r);c=cons[1];u=uid(r,c)
        cap=[];below=[]
        for t in range(1,301):
            a=tr.adjacency(t);_,v=connected_components(csr_matrix(a),directed=False)
            n=np.bincount(v)
            cap.append([100*np.minimum(n,n//l*up).sum()/tr.N for l,up,h in cons])
            below.append([100*n[n<l].sum()/tr.N for l,up,h in cons])
        dump(p/'bounds.json',dict(trace=r['id'],conditions=cons,cap=cap,small=below))
        try:
            ini=boot(tr,u,c);dump(p/'initial.json',ini)
        except Exception:
            dump(p/'init.failure.json',dict(msg=traceback.format_exc()));continue
        for arm in ['TRrs','LRc','Rp10']:
            try:
                a=execute(tr,r,c,u,ini,arm)
                assert np.all(np.array(a['served'])/tr.N*100<=np.array(cap)[:,1]+1e-8)
                dump(p/(arm+'.json'),a)
                print(i,arm,flush=True)
            except Exception:
                dump(p/(arm+'.failure.json'),dict(msg=traceback.format_exc()))
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(hard,[0,1]))

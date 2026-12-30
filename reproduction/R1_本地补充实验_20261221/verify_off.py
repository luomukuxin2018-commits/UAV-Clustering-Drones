"""Independent audit of six complete traces and 30 archives.
Actual future edges reconstructed from the original adjacency API.
Window check uses member tuples, including exact identities, without persistent labels."""
from base import *
from collections import deque
psutil.Process().cpu_affinity([13])
records=[]
for m,n in itertools.product(['M1','M2'],[100,200,400]):
    row=next(r for r in rows if r['N']==n and r['mobility']==m and r['family']=='uniform_rgg' and r['target_degree']==8)
    tr=trace(row);p=tr.positions
    z=load(ROOT/'off'/(row['id']+'.json'))
    edges=[tr.adjacency(t) for t in range(301)]
    check=np.zeros((2,4,8),int);err=np.zeros((2,4),int)
    for t in range(1,291):
        i,j=np.where(np.triu(edges[t],1))
        a=p[t,i]-p[t,j];prev=p[t-1,i]-p[t-1,j]
        def first(condition):
            return np.where(condition.any(0),condition.argmax(0)+1,11)
        ref=first(np.linalg.norm(a+(a-prev)*np.arange(1,11)[:,None,None],axis=2)>tr.r)
        fg=first(np.linalg.norm(p[t+1:t+11,i]-p[t+1:t+11,j],axis=2)>tr.r)
        fa=first(np.stack([~A[i,j] for A in edges[t+1:t+11]]))
        order=np.argsort(-np.linalg.norm(a,axis=1),kind='stable')
        for y,v in enumerate([fg,fa]):
            sel=(ref<11)&(v<11)
            err[y]+=[len(ref),abs(v-ref).sum(),sel.sum(),abs(v[sel]-ref[sel]).sum()]
            for k,w in enumerate([1,3,5,10]):
                pos=v<=w;pr=ref<=w
                check[y,k]+=[len(ref),pos.sum(),pr.sum(),(pos&pr).sum(),pos[order[:pr.sum()]].sum(),(~pos&pr).sum(),(pos&~pr).sum(),(~pos&~pr).sum()]
    assert np.array_equal(check,np.array(z['pred']['count'])[:,:,:8])
    assert np.array_equal(err,z['pred']['mae'])
    for arm in ['TRrs','Rf64','Rp10','LRc','Vs']:
        u=z['units'][1]
        with np.load(RAW/u['unit']/(arm+'W_r1')/'archive.npz',allow_pickle=False) as a:
            cid=a['cid'][1:];head=a['head'][1:];ok=np.unpackbits(a['served'][1:],axis=1,count=n)
        for tag in ['members','heads']:
            counts={w:0 for w in (1,3,5,10)};win=deque(maxlen=10)
            for c,h,b in zip(cid,head,ok):
                d={}
                for i in np.flatnonzero(b):
                    assert c[i]>=0
                    d.setdefault((c[i],h[i] if tag=='heads' else 0),[]).append(i)
                win.append(set((tuple(g),key[1]) for key,g in d.items()))
                for w in counts:
                    if len(win)>=w:counts[w]+=sum(len(x[0]) for x in set.intersection(*list(win)[-w:]))
            for w,total in counts.items():
                assert abs(100*total/(n*(301-w))-u['arms'][arm][tag+str(w)])<1e-8
    records.append(dict(trace=row['id'],edge_predictions=int(check[0,0,0]),archives=5,tests=40))
    print(row['id'],'OK',flush=True)
dump(ROOT/'verify_off.json',records)

from base import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
Ws=[1,3,5,10]; ARMS=['TRrs','TR','R0','Rf64','Rp10','Rp30','LRc','O1','O2','O3','V','O1s','O2s','O3s','Vs']
def stability(z,N):
    cid=z['cid'][1:].astype(np.int32); h=z['head'][1:]
    ok=np.unpackbits(z['served'][1:],axis=1,count=N).astype(bool)
    assert cid.shape==ok.shape==(300,N) and not ok[cid<0].any()
    # A member keeps its set iff the previous set maps entirely to one new group of equal size.
    a=cid+1+np.arange(300,dtype=np.int32)[:,None]*(N+1)
    size=np.bincount(a.ravel(),minlength=300*(N+1))[a]
    lo=np.full(300*(N+1),N+1,np.int32);hi=np.full_like(lo,-2)
    np.minimum.at(lo,a[:-1],cid[1:]);np.maximum.at(hi,a[:-1],cid[1:])
    same=(lo[a[:-1]]==hi[a[:-1]])&(size[:-1]==size[1:])&(cid[:-1]>=0)&(cid[1:]>=0)
    for t in (0,99,200,298):
        for v in (0,N//2,N-1):
            truth=cid[t,v]>=0 and cid[t+1,v]>=0 and np.array_equal(cid[t]==cid[t,v],cid[t+1]==cid[t+1,v])
            assert truth==same[t,v]
    results={}
    for name,keep in [('members',same),('heads',same&(h[:-1]==h[1:]))]:
        change=(~ok).astype('i');change[1:]+=(~keep)
        s=change.cumsum(0,dtype='i')
        for w in Ws:
            results[name+str(w)]=float((ok[:301-w]&(s[w-1:]==s[:301-w])).mean()*100)
    return results
def times(P,r,i,j):
    sq=lambda a:a[...,0]**2+a[...,1]**2
    v=np.diff(P,axis=0);speed=np.sqrt(sq(v));acc=np.sqrt(sq(np.diff(v,axis=0)))
    use=(speed[:-1]>.1)&(speed[1:]>.1)
    angle=np.degrees(np.arccos(np.clip(np.sum(v[:-1]*v[1:],axis=2)[use]/(speed[:-1]*speed[1:])[use],-1,1)))
    out=dict(turn_used=use.mean())
    for tag,data in [('speed',speed),('acc',acc),('turn',angle)]:
        out.update({tag+k:float(val) for k,val in zip(['50','95','Max'],np.quantile(data,[.5,.95,1]))})
    return out
def pred(tr):
    P=tr.positions;r2=tr.r**2;i,j=tr.iu;stats=np.zeros((2,4,9),np.int64);mae=np.zeros((2,4),np.int64)
    # Chunk 10 start times to limit memory. Extra rows correspond to future ground truth only.
    for t0 in range(1,291,10):
        sl=slice(t0-1,t0+20)
        dx=P[sl,:,0][:,i]-P[sl,:,0][:,j];dy=P[sl,:,1][:,i]-P[sl,:,1][:,j]
        inside=dx*dx+dy*dy<=r2
        actual=inside&~np.unpackbits(tr.arrays['bad_bits'][sl],axis=1,count=len(i)).astype(bool)
        for s in range(1,11):
            a,=np.where(actual[s]); u=dx[s,a];v=dy[s,a];du=u-dx[s-1,a];dv=v-dy[s-1,a]
            pr=np.full(len(a),11); gg=pr.copy(); aa=pr.copy()
            for hh in range(10,0,-1):
                pr[(u+du*hh)**2+(v+dv*hh)**2>r2]=hh
                gg[~inside[s+hh,a]]=hh;aa[~actual[s+hh,a]]=hh
            if t0==1 and s==1:
                check=R.LL.lifetimes(P,1,tr.r,tr.adjacency(1),10)
                assert np.array_equal(check[i[a],j[a]],pr)
            order=np.argsort(-(u*u+v*v),kind='stable')
            for y,g in enumerate([gg,aa]):
                both=(pr!=11)&(g!=11)
                mae[y]+=[len(a),np.abs(g-pr).sum(),both.sum(),np.abs(g[both]-pr[both]).sum()]
                for k,w in enumerate(Ws):
                    tp=int(((pr<=w)&(g<=w)).sum());pc=int((pr<=w).sum());pos=int((g<=w).sum())
                    dtp=int((g[order[:pc]]<=w).sum())
                    stats[y,k]+=[len(a),pos,pc,tp,dtp,pc-tp,pos-tp,len(a)-pc-pos+tp,int((pr==g).sum())]
    return dict(count=stats,mae=mae)
def worker(row):
    tr=trace(row);tid=row['id'];n=row['N']
    res={'trace':tid,'N':n,'motion':row['mobility'],'pred':pred(tr),'kin':times(tr.positions,tr.r,*tr.iu),'units':[]}
    for c in cons:
        u=uid(row,c);gs,hs,ts=start(row,c);eta=1+math.ceil(ts)
        lag=[]
        for t in [1,eta]:
            check=R.Checker(tr.adjacency(t),*c)
            valid=sum(len(g) for g,h in zip(gs,hs) if check.head_ok(g,h))
            rehead=sum(len(g) for g in gs if check.best_head(g) is not None and c[0]<=len(g)<=c[1])
            lag.append([valid*100/n,rehead*100/n])
        rec={'unit':u,'start_s':ts,'eta':eta,'initial':lag[0][0],'oldhead':lag[1][0],'rehead':lag[1][1],'arms':{}}
        for arm in ARMS:
            p=RAW/u/(arm+'W_r1');a=load(p/'result.json')
            assert not a['void']['void'] and a['t_last']==300 and a['unit']==u and a['arm']==arm
            v=dict(A=a['summary']['A_node']*100)
            if arm in ('TRrs','Rf64','LRc','Rp10','Vs'):
                with np.load(p/'archive.npz',allow_pickle=False) as z:v.update(stability(z,n))
                assert abs(v['A']-v['members1'])<1e-10
            rec['arms'][arm]=v
        res['units'].append(rec)
    dump(ROOT/'off'/(tid+'.json'),res)
    return tid
def init():
    psutil.Process().cpu_affinity([0,1,2,3])
if __name__=='__main__':
    todo=[r for r in rows if not (ROOT/'off'/(r['id']+'.json')).exists()]
    with ProcessPoolExecutor(4,initializer=init) as ex:
        for k,key in enumerate(ex.map(worker,todo)):print(k+1,flush=True)

from base import *
from offline import ARMS,Ws
import itertools
rng=np.random.default_rng(20261221)
psutil.Process().cpu_affinity([12])
def ci(x):
    lo,hi=np.percentile(x,[2.5,97.5])
    return float(lo),float(hi)
def desc(x):
    x=np.array(x)
    return dict(mean=x.mean(),p50=np.median(x),p95=np.quantile(x,.95),max=x.max())
z=[load(ROOT/'off'/(r['id']+'.json')) for r in rows]
check=list(csv.DictReader((next(X.glob('Q65_*'))/'summary/q65_tradeoff.csv').read_text(encoding='utf-8-sig').splitlines()))
summary=[];mob=[];boot=[];weighted=[];startsum=[];parts=[];fore=[];stabs=[];dmax=0.
for m in ['M1','M2']:
    groups=[[t for t in z if t['motion']==m and t['N']==n] for n in [100,200,400]]
    ng=list(map(len,groups));assert ng==[30,30,27]
    draws=[rng.integers(0,n,(10000,n)) for n in ng]
    def calc(fn):
        ar=[np.array([fn(t) for t in g]) for g in groups]
        return np.array([a.mean(0) for a in ar]), np.stack([a[d].mean(1) for a,d in zip(ar,draws)])
    for n,g in zip([100,200,400],groups):
        subset=[u for t in g for u in t['units']]
        startsum.append(dict(motion=m,N=n,units=len(subset),**desc([u['start_s'] for u in subset]),**{k:np.mean([u[k] for u in subset]) for k in ('initial','oldhead','rehead','eta')}))
        rec=dict(motion=m,N=n)
        for k in g[0]['kin']:
            rec[k]=np.mean([t['kin'][k] for t in g])
            if k.endswith('Max'):rec[k]=max(t['kin'][k] for t in g)
        mob.append(rec)
    pts,bs=calc(lambda t:np.array([[u['arms'][a]['A'] for a in ARMS] for u in t['units']]).mean(0))
    for i,n in enumerate([100,200,400]):
        for k,a in enumerate(ARMS):
            ref=next(float(row['A_node_pct']) for row in check if row['arm']==a and row['motion']==m and row['level']==str(n))
            dmax=max(dmax,abs(pts[i,k]-ref))
    assert dmax<1e-9
    for name,w in [('sizes',[1,1,1]),('traces',ng),('node_time',np.multiply(ng,[100,200,400]))]:
        p=np.average(pts,axis=0,weights=w);b=np.average(bs,axis=0,weights=w)
        for k,a in enumerate(ARMS):
            lo,hi=ci(b[:,k]);dl,dh=ci(b[:,0]-b[:,k])
            weighted.append(dict(motion=m,weight=name,arm=a,value=p[k],lo=lo,hi=hi,TRrs_minus_arm=p[0]-p[k],delta_lo=dl,delta_hi=dh))
    subset=['TRrs','Rf64','Rp10','LRc','Vs']
    for w in Ws:
        for metric in ['members','heads']:
            f=metric+str(w)
            p,b=calc(lambda t:np.array([[u['arms'][a][f] for a in subset] for u in t['units']]).mean(0))
            for i,n in enumerate([100,200,400,'equal']):
                pp=p[i] if i<3 else p.mean(0);bb=b[i] if i<3 else b.mean(0)
                for j,a in enumerate(subset):
                    lo,hi=ci(bb[:,j]);dl,dh=ci(bb[:,0]-bb[:,j])
                    stabs.append(dict(motion=m,N=n,w=w,metric=metric,arm=a,value=pp[j],lo=lo,hi=hi,TRrs_minus_arm=pp[0]-pp[j],delta_lo=dl,delta_hi=dh))
    for y,target in enumerate(['geometry','observed']):
        for k,w in enumerate(Ws):
            xx=[np.array([t['pred']['count'][y][k]+t['pred']['mae'][y] for t in g],dtype=float) for g in groups]
            group_total=np.stack([a.sum(0) for a in xx])
            group_boot=np.stack([a[d].sum(1) for a,d in zip(xx,draws)])
            for i,n in enumerate([100,200,400,'pooled']):
                point=group_total[i] if i<3 else group_total.sum(0)
                bb=group_boot[i] if i<3 else group_boot.sum(0)
                s=np.vstack((point,bb));total,pos,pred,tp,dtp,fp,fn,tn,exact,s0,s1,s2,s3=s.T
                assert np.all(total==pos+fp+tn) and np.all(s0==total)
                ratio=lambda x,y:100*np.divide(x,y,out=np.full_like(x,np.nan),where=(y>0))
                a=dict(motion=m,N=n,target=target,H=w,edges=int(total[0]),breaks=int(pos[0]),predicted=int(pred[0]),TP=int(tp[0]),FP=int(fp[0]),FN=int(fn[0]),TN=int(tn[0]),dist_TP=int(dtp[0]))
                metrics=dict(precision=ratio(tp,pred),recall=ratio(tp,pos),fpr=ratio(fp,total-pos),fnr=ratio(fn,pos),stable_loss=ratio(fn,total-pred),all_keep_loss=ratio(pos,total),distance_precision=ratio(dtp,pred),gain_pp=ratio(tp-dtp,pred),distance_recall=ratio(dtp,pos),truncated_MAE10=s1/s0,paired_MAE10=s3/s2,paired_share10=ratio(s2,s0))
                for key,v in metrics.items():
                    a[key]=v[0];a[key+'_lo'],a[key+'_hi']=ci(v[1:])
                fore.append(a)
table('prediction.csv',fore);table('stable_windows.csv',stabs);table('weights.csv',weighted)
table('motion.csv',mob);table('start_staleness.csv',startsum)
dump(ROOT/'offline_check.json',dict(ntraces=len(z),units=sum(len(t['units']) for t in z),max_error=dmax,arms=ARMS,files=sum(len(u['arms']) for t in z for u in t['units']),windows=sum(len(u['arms']) for t in z for u in t['units'])*5//15))
for a in fore:
    if a['N']=='pooled' and a['H']==10:print(a['motion'],a['target'],*[round(a[k],4) for k in ['edges','precision','recall','distance_precision','gain_pp','gain_pp_lo','gain_pp_hi','stable_loss','all_keep_loss','truncated_MAE10']])
for a in stabs:
    if a['N']=='equal' and a['w']==5 and a['metric']=='members':print(a['motion'],a['arm'],*[round(a[k],3) for k in ['value','TRrs_minus_arm','delta_lo','delta_hi']])
print(startsum)

from base import *
rng=np.random.default_rng(20261221)
_m1=rng.integers(0,5,(3,10000,5)) # consume M1 indices to match summary_local M2 exactly
ix=rng.integers(0,5,(3,10000,5))
out=[]
for r,c in sample():
    if r['mobility']!='M2':continue
    u=uid(r,c)
    rec=dict(unit=u,N=r['N'],layout=r['family'])
    for no,folder in enumerate(['dynamic','repeat'],1):
        for name in ['TRrs','regionOff']:
            j=load(ROOT/folder/u/(name+'.json'))
            assert j['unit']==u and len(j['served'])==300 and abs(np.mean(j['served'])/r['N']*100-j['A'])<1e-9
            if no==1:core=j['cpu']
            assert core==j['cpu']
            rec[name+str(no)]=j['A']
            rec[name+'_events'+str(no)]=j['stats']['reject'] if name=='TRrs' else j['stats']['restored_head']
        rec['d'+str(no)]=rec['TRrs'+str(no)]-rec['regionOff'+str(no)]
    rec['paired']=(rec['d1']+rec['d2'])/2
    rec['base_drift']=rec['TRrs2']-rec['TRrs1']
    rec['alt_drift']=rec['regionOff2']-rec['regionOff1']
    out.append(rec)
table('repeat_pairs.csv',out)
assert len(out)==15
stats=[]
for k in ('d1','d2','paired','base_drift','alt_drift'):
    g=np.array([[r[k] for r in out if r['N']==n] for n in (100,200,400)])
    bb=np.mean([a[q].mean(1) for a,q in zip(g,ix)],axis=0)
    lo,hi=np.quantile(bb,[.025,.975])
    loo=[np.mean([np.delete(row,j).mean() if i==a else row.mean() for a,row in enumerate(g)]) for i in range(3) for j in range(5)]
    stats.append(dict(key=k,mean=g.mean(),lo=lo,hi=hi,pos=int((g>1e-9).sum()),neg=int((g< -1e-9).sum()),zero=int((abs(g)<=1e-9).sum()),min_loo=min(loo),max_loo=max(loo),abs_mean=abs(g).mean(),max_abs=abs(g).max()))
table('repeat_stats.csv',stats)
print(stats)
print('both negative',sum(x['d1']<0 and x['d2']<0 for x in out),'both positive',sum(x['d1']>0 and x['d2']>0 for x in out))
print('by N',[np.mean([x['paired'] for x in out if x['N']==n]) for n in (100,200,400)])

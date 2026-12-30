"""Pair by trajectory, never by tick. Equal weighting within fixed motion / size or layout strata."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
def estimates(rows,keys,strata):
    a=np.array([[r[k] for k in keys] for r in rows])
    layers=defaultdict(list)
    for i,row in enumerate(rows):layers[tuple(row[k] for k in strata)].append(i)
    rng=np.random.default_rng(6261221)
    assert len({len(v) for v in layers.values()})==1
    # Each draw uses the same trajectory indices for every metric.
    idx=np.hstack([rng.choice(layers[s],(10000,len(layers[s]))) for s in sorted(layers)])
    out=[]
    for i,k in enumerate(keys):
        x=a[:,i]
        bootstrap=x[idx].mean(axis=1)
        lo,hi=np.quantile(bootstrap,[.025,.975]);minus=int(np.sum(x< -1e-10));plus=int(np.sum(x>1e-10))
        out.append(dict(metric=k,n=len(rows),mean=x.mean(),lo=lo,hi=hi,negative=minus,tied=len(rows)-minus-plus,
                 positive=plus,minimum=x.min(),maximum=x.max()))
    return out
def group(e):
    return {k:e[k] for k in ['unit','motion','N','family','degree','block']}
def pairs(allwindows,design):
    lookup={(r['unit'],r['arm'],r['mode'],r['profile'],r['phase']):r for r in allwindows}
    shorts=[];longs=[]
    for e in design:
        u=e['unit']
        if e['batch']=='short':
            vals={}
            for metric in ['A','migration','wall_s','outside','hop']:
                t,l,y,z,d=[lookup[u,arm,mode,'short','all'][metric] for arm,mode in [('TRrs','strict'),('LRc','strict'),
                              ('TRrs','net'),('LRc','net'),('TRrs','detach')]]
                stats=dict(TRrs=t,LRc=l,strict=t-l,TRrs_net=y,LRc_net=z,net=y-z,TRrs_change=t-y,LRc_change=l-z,
                           interaction=(t-l)-(y-z),detach_TRrs=d,detach_gap=d-l,detach_change=d-t)
                vals.update({metric+'_'+key:v for key,v in stats.items()})
            shorts.append(dict(**group(e),**vals))
        else:
            for phase in dict.fromkeys(r['phase'] for r in allwindows if r['unit']==u):
                vals={}
                for metric in ['A','migration','wall_s','outside','hop','rebuilds','cancelled']:
                    t,l,y,z=[lookup[u,arm,'strict',p,phase][metric] for p in ['base','strong'] for arm in ['TRrs','LRc']]
                    stats=dict(TRrs_base=t,LRc_base=l,base=t-l,TRrs_strong=y,LRc_strong=z,strong=y-z,
                               TRrs_change=y-t,LRc_change=z-l,interaction=(y-z)-(t-l))
                    vals.update({metric+'_'+key:v for key,v in stats.items()})
                longs.append(dict(**group(e),phase=phase,**vals))
    return shorts,longs
def main():
    design=read(D/'design.json')['entries']
    paths=[D/'checked'/(e['unit']+'.json') for e in design]
    assert all(p.exists() for p in paths) and len(set(paths))==72
    reports=[r for p in paths for r in read(p)]
    units=[r['units'] for r in reports]
    assert len(units)==348 and sum(r['frames'] for r in units)==147600
    windows=[x for r in reports for x in r['windows']]
    decisions=[x for r in reports for x in r['gate']]
    divergence=[x for r in reports for x in r['divergence']]
    assert len(windows)==300+48*9
    for label,data in [('units',units),('windows',windows),('decisions',decisions),('divergence',divergence)]:
        table(label+'.csv',data)
    short,long=pairs(windows,design)
    assert len(short)==60 and len(long)==12*9
    table('short_pairs.csv',short);table('long_pairs.csv',long)
    eff=[]
    for m in ('all','M1','M2'):
        s=[r for r in short if m=='all' or r['motion']==m]
        for n in ['all',100,200,400]:
            g=[r for r in s if n=='all' or r['N']==n]
            for v in estimates(g,list(short[0])[6:],['motion','N']):
                eff.append(dict(batch='short',motion=m,N=n,phase='all',**v))
        for phase in dict.fromkeys(r['phase'] for r in long):
            g=[r for r in long if (m=='all' or r['motion']==m) and r['phase']==phase]
            for v in estimates(g,list(long[0])[7:],['motion','family']):
                eff.append(dict(batch='long',motion=m,N=400,phase=phase,**v))
    table('effects.csv',eff)
    for batch in ['short','long']:
        for k in ['units','decisions']:
            items=units if k=='units' else decisions
            cols=['batch','arm','mode','profile']+(['kind'] if k=='decisions' else [])
            fields=list(items[0])[list(items[0]).index('calls'):]
            if k=='units':fields=fields[:fields.index('first_change')]+['wall','elapsed']
            counts=defaultdict(Counter)
            for r in items:
                if r['batch']==batch:
                    dest=counts[tuple(r[col] for col in cols)]
                    dest.update({key:r[key] for key in fields})
            table(batch+'_'+k+'_totals.csv',[dict(**dict(zip(cols,key)),**{f:c[f] for f in fields}) for key,c in sorted(counts.items())])
    sums=[]
    for batch,m,arm,mode,n in [('short',m,a,k,None) for m in ['M1','M2'] for a,k in [('TRrs','strict'),('TRrs','net'),('TRrs','detach'),('LRc','strict'),('LRc','net')]]+[
            ('long',m,a,'strict',400) for m in ['M1','M2'] for a in ['TRrs','LRc']]:
        for phase in dict.fromkeys(r['phase'] for r in windows if r['batch']==batch):
            for p in (['short'] if batch=='short' else ['base','strong']):
                sub=[r for r in windows if r['phase']==phase and r['profile']==p and r['arm']==arm and r['mode']==mode and r['motion']==m]
                sums.append(dict(batch=batch,motion=m,arm=arm,mode=mode,profile=p,phase=phase,n=len(sub),
                          **{k:np.mean([r[k] for r in sub]) for k in list(sub[0])[list(sub[0]).index('A'):]}))
    table('window_means.csv',sums)
    summary=[]
    for batch,mode in [('short','strict'),('short','net'),('short','detach'),('long','strict')]:
        s=[r for r in units if r['batch']==batch and r['mode']==mode]
        summary.append(dict(batch=batch,mode=mode,runs=len(s),**{k:sum(r[k] for r in s) for k in
           ['frames','calls','hits','settled','decisions','accepted','rejected','illegal_despite_net','new_real','new_illegal','changed_heads']}))
    assert all(s['new_illegal']==0 for s in summary if s['mode']!='net')
    save('totals.json',summary)
    print(summary)
if __name__=='__main__':main()

"""Paired path contrasts, interactions and within-layout whole-trajectory resampling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
def rows(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dist(r):
    assert len(r)==6 and [x['family'] for x in r]==['holes']*3+['uniform_rgg']*3
    rng=np.random.default_rng(6261221)
    idx=np.concatenate([rng.integers(0,3,(10000,3)),3+rng.integers(0,3,(10000,3))],axis=1)
    exact=np.array(list(itertools.product(*([range(3)]*3+[range(3,6)]*3))))
    for k in list(r[0])[4:]:
        a=np.array([x[k] for x in r],float)
        lo,hi=np.percentile(a[idx].mean(axis=1),[2.5,97.5])
        el,eh=np.percentile(a[exact].mean(axis=1),[2.5,97.5])
        yield dict(phase=r[0]['phase'],contrast=r[0]['contrast'],metric=k,mean=a.mean(),lo=lo,hi=hi,
              exactlo=el,exacthi=eh,minimum=a.min(),maximum=a.max(),negative=int(sum(a< -1e-9)),tied=int(sum(abs(a)<=1e-9)),
              positive=int(sum(a>1e-9)),holes=a[:3].mean(),uniform=a[3:].mean())
def diff(X):
    z=X['000'];q={'absolute':z}
    for k,v in X.items():
        q['value_'+k]=v
        if k!='000':q[k+'-000']=v-z
    for i,x in enumerate('SDA'):
        changes={}
        for k in X:
            if not set(k)<=set('01') or k[i]!='0':continue
            b=k[:i]+'1'+k[i+1:]
            d=X[b]-X[k];changes[k]=d;q[b+'~'+k]=d
        q['mean_'+x]=sum(changes.values())/4
        q['allocated_'+x]=sum((2 if b.count('1') in (0,2) else 1)*d for b,d in changes.items())/6
    assert np.allclose(sum(q['allocated_'+v] for v in 'SDA'),X['111']-z)
    for i,j in [(0,1),(0,2),(1,2)]:
        name='SDA'[i]+'SDA'[j]
        def code(a,b,c):
            v=[str(c)]*3;v[i]=str(a);v[j]=str(b)
            return X[''.join(v)]
        for k in [0,1]:
            q['interaction_'+name+'_'+str(k)]=code(1,1,k)-code(0,1,k)-code(1,0,k)+code(0,0,k)
        q['interaction_'+name]=(q['interaction_'+name+'_0']+q['interaction_'+name+'_1'])/2
    q['interaction_SDA']=q['interaction_SD_1']-q['interaction_SD_0']
    return q
def main():
    plan=read(D/'design.json');units=[];windows=[];tasks=[];check={};series=[]
    for e in plan['cases']:
        u=e['unit'];hist=read(S/'raw/long'/u/'TRrs_strong.json.gz')
        ref={c['id']:c for c in hist['calls']}
        check={a:read(D/'checked'/(u+'_'+a+'.json')) for a in plan['arms']}
        tokens={}
        lr=read(S/'raw/long'/u/'LRc_strong.json.gz')['served']
        for a,d in check.items():
            units.append(d['counts']);windows+=d['windows'];tasks+=d['tasks']
            assert d['served'][:300]==hist['served'][:300]
            for k,ev in d['keyed'].items():
                t,kind,source,task,token,h=ev
                if source=='frozen':
                    c=ref[task]
                    assert t==c['t_launch'] and kind==c['kind']
                    h0=hashlib.sha256(json.dumps([c[x] for x in ['proposal','v_s','cpu_s','wall_s','returned_stage']]).encode()).hexdigest()
                    assert h0==h,(u,a,k)
                else:
                    assert [t,kind,source,task,token,h]==check[source]['keyed'][task]
                if kind!='split':
                    assert tokens.setdefault(token,h)==h
        for start in range(1,931,30):
            series.append(dict(unit=u,family=e['family'],first=start,last=start+29,LRc=np.mean(lr[start-1:start+29])/4,
                **{k:np.mean(d['served'][start-1:start+29])/4 for k,d in check.items()}))
    assert len(units)==60 and sum(x['frames'] for x in units)==55860
    totals={k:sum(r[k] for r in units) for k in list(units[0])[4:]}
    assert totals['invalid_installs']==0
    assert totals['novel']==int([s for s in (D/'run_matrix.log').read_text(encoding='utf8').splitlines() if 'distinct new solver calls' in s][0].split()[-1])
    save('totals.json',totals)
    for k,v in [('run_checks',units),('windows',windows),('tasks',tasks),('series30',series)]:table(k+'.csv',v)
    dims=list(windows[0])[5:];result=[];means=[];work=[]
    for phase in dict.fromkeys(r['phase'] for r in windows):
        for e in plan['cases']:
            x={r['arm']:np.array([r[k] for k in dims]) for r in windows if r['phase']==phase and r['unit']==e['unit']}
            for name,v in diff(x).items():
                if name=='absolute':continue
                result.append(dict(unit=e['unit'],family=e['family'],phase=phase,contrast=name,**dict(zip(dims,v))))
        for arm in plan['arms']:
            sub=[r for r in windows if r['phase']==phase and r['arm']==arm]
            assert len(sub)==6
            means.append(dict(phase=phase,arm=arm,**{k:np.mean([r[k] for r in sub]) for k in dims},
                  worst_A=min(r['A'] for r in sub),best_A=max(r['A'] for r in sub),
                  any_zero=sum(r['zero']>0 for r in sub),longest_low=max(r['low_streak'] for r in sub),
                  longest_zero=max(r['zero_streak'] for r in sub)))
            for kind in ['local','split','rebuild']:
                q=[r for r in tasks if r['phase']==phase and r['arm']==arm and r['kind']==kind]
                work.append(dict(phase=phase,arm=arm,kind=kind,**{k:sum(r[k] for r in q) for k in list(q[0])[6:]}))
    table('condition_means.csv',means);table('condition_work.csv',work)
    groups=defaultdict(list)
    for r in result:groups[r['phase'],r['contrast']].append(r)
    table('paired_paths.csv',result)
    table('effects.csv',[v for q in groups.values() for v in dist(q)])
    print(totals,flush=True)
if __name__=='__main__':main()

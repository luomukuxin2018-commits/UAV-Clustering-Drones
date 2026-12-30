"""Descriptive intervals on frozen paired traces."""
from pathlib import Path
import collections, csv, itertools, hashlib
import numpy as np
out=Path(__file__).resolve().parent
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def save(name,data):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

assert __debug__
units=rows(out/'window_units.csv')
groups=collections.defaultdict(dict)
for r in units:
    for size in (['all',r['N']] if r['profile']=='short' else [r['N']]):
        key=(r['cohort'],r['profile'],r['motion'],size,r['phase'])
        assert r['arm'] not in groups[key].setdefault(r['unit'],{})
        groups[key][r['unit']][r['arm']]=r
    a=lambda k:float(r[k])
    for w in [1,3,5,10]:
        assert 100>=a(f'C{w}')>=a(f'M{w}')>=a(f'F{w}')>=0
    assert abs(a('start5')-sum(a(k) for k in ['lost_compliance','member_change','head_change','F5']))<1e-9
stats=rows(out/'window_summary.csv')
assert len(stats)==len(groups)*16
for key,pairs in groups.items():
    levels=collections.defaultdict(list)
    for i,u in enumerate(sorted(pairs)):
        stratum=pairs[u]['TRrs']['N'] if key[1]=='short' else u.rsplit('-b',1)[0]
        levels[stratum].append(i)
    rng=np.random.default_rng(6261221)
    if key[1]=='short':
        ids=np.hstack([rng.choice(r,(10000,len(r))) for r in levels.values()])
    else:
        assert sorted(map(len,levels.values()))==[3,3]
        sets=[list(itertools.product(r,repeat=3)) for r in levels.values()]
        ids=np.array([a+b for a,b in itertools.product(*sets)])
    for r in stats:
        if tuple(r[v] for v in ['cohort','profile','motion','N','phase'])!=key:continue
        k=r['metric']
        x=np.array([[float(pairs[u][arm][k]) for arm in ['TRrs','LRc']] for u in sorted(pairs)])
        delta=x[:,0]-x[:,1]
        assert abs(delta.mean()-float(r['delta_pp']))<1e-8
        r['resamples']=len(ids)
        r['lo95_pp'],r['hi95_pp']=np.quantile(delta[ids].mean(axis=1),[.025,.975])
assert all('lo95_pp' in r for r in stats)
save('paired_intervals.csv',stats)

"""Longest zero intervals, including spillover across withdrawal. Count accepted changes by decision time."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
def compute(root,name):
    out=[]
    for p in sorted(root.glob('M2*')):
        a=read(p/('TRrs_strong.json.gz' if name=='primary' else 'TRrs_strict.json.gz'))
        b=read(p/('LRc_strong.json.gz' if name=='primary' else 'LRc_strict.json.gz'))
        for method in (['strict'] if name=='primary' else ['strict','detach']):
            if method=='detach':a=read(p/'TRrs_detach.json.gz')
            zeros=[e for e in range(1,1201) if a['served'][e-1]==0]
            blocks=[list(q) for _,q in itertools.groupby(enumerate(zeros),key=lambda r:r[1]-r[0])]
            longest=max(blocks,key=len,default=[])
            q=[t for t in zeros if 301<=t<=900]
            raw=[e for e in a['installs'] if p.name=='M2-uniform_rgg-b0' and name=='primary' and 570<=e['t']<=900]
            stats=dict(trial=name,unit=p.name,mode=method,zero_on=len(q),LRc_zero_on=sum(x==0 for x in b['served'][300:900]),
                     longest_full=len(longest),start=longest[0][1] if longest else None,end=longest[-1][1] if longest else None,
                     LRc_A_during_longest=np.mean([b['served'][t-1] for i,t in longest])/4 if longest else None)
            if raw:
                assert Counter((e['kind'],e['outcome']) for e in raw)==Counter({('split','rejected'):153,('rebuild','rejected'):27})
                assert len(longest)==185 and stats['start']==724 and stats['end']==908
                table('example_decisions.csv',[dict(t=e['t'],task=e['task'],kind=e['kind'],outcome=e['outcome'],
                        pieces=len(e['decisions']),illegal_pieces=sum(bool(d['invalid']) for d in e['decisions']),
                        served=a['served'][e['t']-1]) for e in raw])
            out.append(stats)
    table(('' if name=='primary' else 'diagnostics/')+'zero_intervals.csv',out)
if __name__=='__main__':
    compute(D/'raw/long','primary')
    if (D/'diagnostics/pairs.csv').exists():compute(D/'diagnostics/raw/long','extra')

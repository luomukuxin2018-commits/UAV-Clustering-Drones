"""Identify stagnant memberships and account for all on-period strict decisions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measures import *
def stagnant(j,unit,trial):
    old=labels(j['frames'][299]);changes=[];low=0;unchanged=0
    for i in range(300,900):
        frm=labels(j['frames'][i])
        diff=old.keys()!=frm.keys()
        if j['served'][i]<200:
            low+=1
            if not diff:unchanged+=1
        changes.append(diff);old=frm
    stalls=[]
    for changed,run in itertools.groupby(enumerate(changes,start=301),key=lambda x:x[1]):
        z=[i for i,_ in run]
        if not changed:
            stalls.append((len(z),z[0],z[-1],float(np.mean(j['served'][z[0]-1:z[-1]]))/4))
    longest,a,b,value=max(stalls,default=(0,None,None,None))
    out=dict(trial=trial,unit=unit,arm=j['arm'],mode=j['mode'],profile=j['profile'],changed=sum(changes),
        longest_no_change=longest,first=a,last=b,A_stagnant=value,below_half=low,below_half_no_change=unchanged)
    for k in ['local','split','rebuild']:
        ev=[e for e in j['installs'] if e['kind']==k and 301<=e['t']<=900]
        pieces=[d for e in ev for d in e['decisions']]
        bad=[d for d in pieces if d['invalid']]
        def vol(ds):return sum(sum(len(g) for g,h in d['candidate']) for d in ds)
        out.update({k+'_'+name:num for name,num in dict(
            events=len(ev),changes=sum(e['outcome'] in ('installed','partial') for e in ev),
            pieces=len(pieces),accepted=sum(d['accepted'] for d in pieces),bad=len(bad),
            only_size_one=sum(all(len(g)==1 for g,r in d['invalid']) and d['score_new']>=d['score_old'] for d in bad),
            bad_head=sum(any(r=='head' for g,r in d['invalid']) for d in bad),
            volume=vol(pieces),refused_volume=vol([d for d in pieces if not d['accepted']]),
            illegal_volume=vol(bad),large_illegal=sum(vol([d])>=200 for d in bad),
            legal_worse=sum((not d['invalid']) and not d['accepted'] for d in pieces)).items()})
    return out
if __name__=='__main__':
    stats=[stagnant(read(f),f.parent.name,'primary') for f in sorted((D/'raw/long').glob('M*/*_*.json.gz'))]
    assert len(stats)==48
    table('long_maintenance.csv',stats)

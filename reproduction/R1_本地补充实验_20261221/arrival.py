"""Pre-revision main batch: actual scheduled delay and checks at arrival.
No rerun. Count local submissions with and without proposals, do not code censored tasks as rejections."""
from base import *
from collections import defaultdict,Counter
import gzip
psutil.Process().cpu_affinity([11])
out=defaultdict(Counter);nfiles=0
for r in rows:
    for c in cons:
        d=RAW/uid(r,c)/'TRrsW_r1'
        a=json.loads(gzip.decompress((d/'calls.json.gz').read_bytes()))
        j=load(d/'result.json')
        assert len(a)==j['controller']['calls'] and sum(i['outcome']=='reject_illegal' for i in a)==j['controller']['reject_illegal']
        nfiles+=1
        for e in a:
            delta=e['t_release']-e['t_launch']
            assert e['delay']==max(1,math.ceil(e['v_s'])) and delta==e['delay']+e['queue_wait']
            assert e['outcome'] in ('installed','reject_illegal','failed','censored','cancelled')
            bucket='1' if delta==1 else '2-3' if delta<=3 else '4-10' if delta<=10 else '>10'
            for n in (r['N'],'all'):
                for k in (bucket,'all'):
                    row=out[r['mobility'],n,e['kind'],k]
                    row.update(submitted=1,beyond_horizon=int(delta>10),queued=int(e['queue_wait']>0))
                    row[e['outcome']]+=1
                    if e['kind']=='rebuild' and e['outcome']=='installed':
                        row['rebuild_removed']+=int(e['n_rejected_clusters'])
assert nfiles==522
summary=[]
for (m,n,task,b),row in out.items():
    den=row['installed']+row['reject_illegal']
    summary.append(dict(motion=m,N=n,kind=task,scheduled_delay=b,**{k:row[k] for k in 'submitted beyond_horizon queued installed reject_illegal failed censored cancelled rebuild_removed'.split()},reject_pct=100*row['reject_illegal']/den if den and task=='local' else ''))
table('arrival.csv',summary)
for row in summary:
    if row['N']=='all':print(row)

"""Local strict closed-loop tests. Run in a fresh archive."""
import sys,itertools,os,multiprocessing,platform,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from p1_common import OUT,PAPER,P0,R,inputs,psutil,np,hashbytes,part,write,read
from feedback import SOURCE,lr_feedback,tr_feedback,validate
from matched import Matcher
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
Z=PAPER/'R1_闭环与400架压力_本地补实验_20261221'
sys.path.append(str(Z))
from stress400 import scenarios
def now():return datetime.datetime.now().isoformat(timespec='seconds')
class Short:
    def __init__(self,tr):
        self.N,self.r,self.positions=tr.N,tr.r,tr.positions
        self.frames=[tr.adjacency(t) for t in range(301)]
        self.keys=[hashbytes(np.packbits(a)) for a in self.frames]
    def adjacency(self,t):return self.frames[t]
def loadcase(e):
    c=tuple(e['constraint']);u=e['unit']
    if e['batch']=='short':
        r,=[r for r in inputs.rows if r['id']==u.rsplit('-L',1)[0]]
        g,h,_=inputs.start(r,c)
        assert inputs.sha(inputs.RAW/u/'start_GL/partition.json')==e['start_sha256'] and r['sha256']==e['trace_sha256']
        graphs={'short':Short(inputs.trace(r))}
    else:
        path=Z/'stress_raw'/u
        assert inputs.sha(path/'input.npz')==e['trace_sha256'] and inputs.sha(path/'initial.json')==e['start_sha256']
        tr=R.T.Trace(path/'input.npz');r=tr.meta
        v,stats=scenarios(tr)
        assert stats==read(path/'graph.json.gz')['rows']
        graphs=dict(zip(['base','strong'],v));u=inputs.uid(r,c)
        s=read(path/'initial.json');g,h=s['groups'],s['heads']
    return u,c,r,g,h,graphs
def run(e,cpu):
    unit=e['unit'];batch=e['batch'];folder=OUT/'raw'/batch/unit
    print(now(),'start',cpu,batch,unit,flush=True)
    u,c,r,g,h,graphs=loadcase(e)
    init=part(zip(g,h));limit=e['limit']
    check=R.Checker(next(iter(graphs.values())).adjacency(1),*c)
    assert all(check.head_ok(g0,h0) for g0,h0 in init)
    write(folder/'topology.json.gz',{k:v.keys for k,v in graphs.items()})
    for arm in e['arms']:
        memo=Matcher(300)
        prefix=None
        for label in e['order'][arm]:
            mode,profile=(label,'short') if batch=='short' else ('strict',label)
            tr=graphs[profile];memo.begin(label,tr.keys)
            fn=tr_feedback if arm=='TRrs' else lr_feedback
            raw=fn(tr,r,c,u,g,h,limit,mode,memo)
            validate(raw,tr.N,limit,init)
            assert len(memo.notes)==len(raw['calls'])
            if mode!='net':
                prior=dict(init)
                for t,frame in enumerate(raw['frames'],1):
                    chk=R.Checker(tr.adjacency(t),*c)
                    assert all((gg in prior and prior[gg]==hh) or chk.head_ok(gg,hh) for gg,hh in frame),(unit,arm,label,t)
                    prior=dict(frame)
            if batch=='long':
                if prefix is not None:assert prefix==raw['frames'][:300]
                else:prefix=raw['frames'][:300]
            record=dict(**raw,unit=unit,source_unit=u,arm=arm,cpu=cpu,mode=mode,profile=profile,
                        N=tr.N,motion=r['mobility'],block=r['block'],constraint=c,
                        input_trace_sha256=e['trace_sha256'],input_start_sha256=e['start_sha256'],initial=init)
            write(folder/(arm+'_'+label+'.json.gz'),record)
            print(now(),'done',cpu,unit,arm,label,len(raw['calls']),sum(x['matched'] for x in raw['calls']),round(raw['elapsed'],2),flush=True)
            del record,raw
        del memo
    write(folder/'complete.json',dict(cpu=cpu,arms=e['arms'],order=e['order'],finished=now()))
def lane(cpu,jobs):
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity()==[cpu]
    for e in jobs:
        if not (OUT/'raw'/e['batch']/e['unit']/'complete.json').exists():run(e,cpu)
def register():
    entries=[];cost={}
    for e in read(P0/'units.json'):
        i=e['index'];b=e['block']
        e.update(batch='short',limit=300)
        tr=list(itertools.permutations(['strict','net','detach']))[(i+3*b)%6]
        lr=['strict','net'][::1 if (i//2+b)%2==0 else -1]
        e.update(arms=['TRrs','LRc'][::1 if (i+b)%2==0 else -1],order=dict(TRrs=tr,LRc=lr))
        entries.append(e)
        cost[e['unit']]=8+sum(r['wall_s'] for r in read(Z/'closed_raw'/e['unit']/'TRrs.json.gz')['calls'])*1.45
    assert len(entries)==60
    for j,(m,f,b) in enumerate(read(Z/'stress_design.json')['cases']):
        u=f'{m}-{f}-b{b}';p=Z/'stress_raw'/u
        arms=['TRrs','LRc'][::1 if j%2==0 else -1]
        order=['base','strong'][::1 if (b+(m=='M2'))%2==0 else -1]
        entries.append(dict(index=j,batch='long',limit=1200,N=400,family=f,degree=12,motion=m,block=b,unit=u,
                    constraint=[8,12,3],arms=arms,order=dict(TRrs=order,LRc=order[::-1]),
                    trace_sha256=inputs.sha(p/'input.npz'),start_sha256=inputs.sha(p/'initial.json')))
        cost[u]=sum(read(p/f'TRrs_{w}.json.gz')['elapsed'] for w in ['base','strong'])+25
    assert len(entries)==72
    cores=list(range(12));lanes={c:[] for c in cores};weights=dict.fromkeys(cores,0)
    for e in sorted(entries,key=lambda r:-cost[r['unit']]):
        cpu=min(cores,key=weights.get)
        lanes[cpu].append(e);weights[cpu]+=cost[e['unit']]
    return dict(created=now(),cpu=platform.processor(),python=sys.version,solver=inputs.sha(R.MQR.__file__),
                adapter=hashbytes(SOURCE.encode()),code={p.name:inputs.sha(p) for p in OUT.glob('*.py')},
                lanes=lanes,entries=entries)
if __name__=='__main__':
    multiprocessing.freeze_support()
    assert (OUT/'baseline_verified.json').exists()
    dest=OUT/'design.json'
    if not dest.exists():
        write(dest,register())
        (OUT/'controller_snapshot.txt').write_text(SOURCE,encoding='utf8')
    design=read(dest)
    assert design['adapter']==hashbytes(SOURCE.encode())
    for p,h in design['code'].items():assert inputs.sha(OUT/p)==h
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=len(design['lanes'])) as pool:
        jobs=[pool.submit(lane,int(c),jobs) for c,jobs in design['lanes'].items()]
        for f in jobs:f.result()
    print(now(),'complete',round(perf_counter()-start,2),flush=True)

"""Six frozen inputs, exact replay check, then paired branching interventions."""
import sys,datetime,platform,multiprocessing as mp,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from concurrent.futures import ProcessPoolExecutor,as_completed
from p1_common import OUT,PAPER,read,write,part,R,inputs,psutil,np,hashbytes
from feedback import SOURCE,tr_feedback,validate
from interventions import Kernel
from itertools import product
Z=PAPER/'R1_闭环与400架压力_本地补实验_20261221'
S=PAPER/'R1_严格逐簇闭环_本地补实验_20261221'
sys.path.append(str(Z))
from stress400 import panels
LIMIT=931
ARMS=[''.join(x) for x in product('01',repeat=3)]+['N00','00L']
SPECS=[r for r in read(S/'design.json')['entries'] if r['batch']=='long' and r['motion']=='M2']
assert len(SPECS)==6
def now():return datetime.datetime.now().isoformat(timespec='seconds')
class Topology:
    def __init__(self,tr,keys):
        self.positions,self.r,self.N=tr.positions,tr.r,tr.N
        self.frames=[]
        for t in range(LIMIT+1):
            a=tr.adjacency(t)
            if 301<=t<=900:
                i,j=np.where(np.triu(a,1));rm=panels(self.positions[t],i,j,tr.arrays['region'])
                a=a.copy()
                a[i[rm],j[rm]]=a[j[rm],i[rm]]=False
            assert hashbytes(np.packbits(a))==keys[t]
            self.frames.append(a)
    def adjacency(self,t):return self.frames[t]
def run(e,arm,cpu,owners,answers):
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity()==[cpu]
    name=e['unit'];c=tuple(e['constraint']);p=Z/'stress_raw'/name
    print(now(),'start',name,arm,cpu,flush=True)
    assert inputs.sha(p/'input.npz')==e['trace_sha256'] and inputs.sha(p/'initial.json')==e['start_sha256']
    tr=R.T.Trace(p/'input.npz');r=tr.meta;u=inputs.uid(r,c)
    s=read(p/'initial.json');g,h=s['groups'],s['heads']
    hist=read(S/'raw/long'/name/'TRrs_strong.json.gz')
    keys=read(S/'raw/long'/name/'topology.json.gz')['strong']
    graph=Topology(tr,keys)
    memo=Kernel(name,arm,keys,hist,owners,answers)
    raw=tr_feedback(graph,r,c,u,g,h,LIMIT,arm,memo)
    initial=part(zip(g,h))
    validate(raw,400,LIMIT,initial)
    frames=raw['frames'];calls=raw['calls']
    n=LIMIT if arm=='000' else 300
    assert raw['served'][:n]==hist['served'][:n]
    assert all(frames[t]==part(hist['frames'][t]) for t in range(n))
    if arm=='000':
        ref={v['id']:v for v in hist['calls'] if v['t_launch']<LIMIT}
        assert len(ref)==len(calls)
        for call in calls:
            v=ref[call['id']]
            for k in ['kind','t_launch','t_release','v_s','seed','returned_stage']:
                assert call[k]==v[k],(name,k,call['id'])
            if v['proposal'] is not None:assert part(v['proposal'])==call['proposal']
            else:assert call['proposal'] is None
            if v['t_release']<=LIMIT:assert call['outcome']==v['outcome']
    previous=dict(initial)
    for t,frame in enumerate(frames,1):
        chk=R.Checker(graph.adjacency(t),*c)
        assert all(len(gr)>1 and ((gr in previous and previous[gr]==hd) or chk.head_ok(gr,hd)) for gr,hd in frame)
        previous=dict(frame)
    record=dict(**raw,unit=name,source_unit=u,arm=arm,cpu=cpu,motion='M2',N=400,initial=initial,
                constraint=c,trace=e['trace_sha256'],start=e['start_sha256'],novel_solver_runs=memo.cold)
    write(OUT/'raw'/name/(arm+'.json.gz'),record)
    print(now(),'done',name,arm,cpu,len(calls),memo.cold,round(raw['elapsed'],2),flush=True)
    return cpu
def main():
    assert (OUT/'baseline_verified.json').exists()
    ncores=12
    design=dict(cases=SPECS,arms=ARMS,order=['000','001','011','101','111','100','010','110','N00','00L'],
                limit=LIMIT,created=now(),python=sys.version,cpu=platform.processor(),
                source=hashbytes(SOURCE.encode()),files={p.name:inputs.sha(p) for p in OUT.glob('*.py')})
    reg=OUT/'design.json'
    assert not reg.exists()
    write(reg,design)
    (OUT/'controller_snapshot.txt').write_text(SOURCE,encoding='utf8')
    start=time.perf_counter()
    with mp.Manager() as m,ProcessPoolExecutor(ncores) as pool:
        owners=m.dict();answers=m.dict()
        fs=[pool.submit(run,e,'000',i,owners,answers) for i,e in enumerate(SPECS)]
        for f in as_completed(fs):f.result()
        print(now(),'ALL BASELINES MATCH',flush=True)
        queue=[(e,a) for i,a in enumerate(design['order'][1:]) for e in SPECS[i%6:]+SPECS[:i%6]]
        def go(i):
            e,a=queue.pop(0)
            return pool.submit(run,e,a,i,owners,answers)
        fs={go(i) for i in range(ncores)}
        while fs:
            f=next(as_completed(fs));fs.remove(f);i=f.result()
            if queue:fs.add(go(i))
        print(now(),'distinct new solver calls',len(answers),flush=True)
    print(now(),'complete',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    mp.freeze_support();main()

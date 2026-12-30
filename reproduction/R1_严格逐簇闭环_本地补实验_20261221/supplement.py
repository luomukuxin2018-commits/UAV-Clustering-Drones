"""Post hoc paired runs on all six M2 shield trajectories. Separate fresh clocks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import *
import gc
T=OUT/'diagnostics'
def extra(e):
    j=e['index'];cpu=j
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity()==[cpu]
    unit=e['unit'];dest=T/'raw/long'/unit
    print(now(),'start',unit,cpu,flush=True)
    u,c,r,g,h,graphs=loadcase(e);tr=graphs['strong'];del graphs
    write(dest/'topology.json.gz',{'strong':tr.keys})
    init=part(zip(g,h))
    for arm in e['arms']:
        memo=Matcher(1200)
        for mode in e['order'][arm]:
            memo.begin(mode,tr.keys)
            fn=tr_feedback if arm=='TRrs' else lr_feedback
            raw=fn(tr,r,c,u,g,h,1200,mode,memo)
            validate(raw,400,1200,init)
            prior=dict(init)
            for t,frame in enumerate(raw['frames'],1):
                chk=R.Checker(tr.adjacency(t),*c)
                assert all(len(gr)>1 and ((gr in prior and prior[gr]==hd) or chk.head_ok(gr,hd)) for gr,hd in frame)
                prior=dict(frame)
            assert len(memo.notes)==len(raw['calls'])
            write(dest/(arm+'_'+mode+'.json.gz'),dict(**raw,unit=unit,source_unit=u,arm=arm,cpu=cpu,
                        mode=mode,profile='strong',N=400,motion='M2',block=r['block'],constraint=c,
                        input_trace_sha256=e['trace_sha256'],input_start_sha256=e['start_sha256'],initial=init))
            print(now(),'done',unit,arm,mode,len(raw['calls']),sum(x['matched'] for x in raw['calls']),round(raw['elapsed'],2),flush=True)
            del raw
        del memo
        gc.collect()
    write(dest/'complete.json',dict(cpu=cpu,arms=e['arms'],order=e['order'],finished=now()))
if __name__=='__main__':
    multiprocessing.freeze_support()
    orig=read(OUT/'design.json')
    assert orig['adapter']==hashbytes(SOURCE.encode())
    for fn,h in orig['code'].items():assert inputs.sha(OUT/fn)==h
    cases=[dict(e,arms=['TRrs','LRc'][::1 if e['index'] in [0,2,5] else -1],
                order=dict(LRc=['strict'],TRrs=['strict','detach'][::1 if e['index']%2==0 else -1]))
           for e in orig['entries'] if e['batch']=='long' and e['motion']=='M2']
    assert len(cases)==6 and [e['index'] for e in cases]==list(range(6))
    assert not (T/'design.json').exists()
    write(T/'design.json',dict(created=now(),entries=cases,program=inputs.sha(__file__)))
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(extra,cases))
    print(now(),'complete',flush=True)

"""Repeat the preselected recovery arm on the other measured anchor. Same code, separate raw records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_matrix as rm,monitor as mon
import types,os,time,datetime,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from measures import D,S,read,digest,save
from p1_common import psutil
R=D/'retest'
def redirect(f):
    # Replace only the read path of the archived strict history. Topology, seeds
    # and inputs still come from the primary manifest for both measurement sets.
    space=f.__globals__.copy()
    fetch=space['read']
    def get(path):
        if path.name=='TRrs_strong.json.gz':
            assert path.parent.parent==S/'raw/long'
            path=S/'diagnostics/raw/long'/path.parent.name/'TRrs_strict.json.gz'
        return fetch(path)
    space.update(OUT=R,D=R,read=get,save=lambda name,record:save('retest/'+name,record))
    return types.FunctionType(f.__code__,space,f.__name__,f.__defaults__,f.__closure__)
def run_pair(e,core):
    run=redirect(rm.run)
    for a in ['000','001']:run(e,a,core,{}, {})
    return e['unit']
def check(e):
    psutil.Process().cpu_affinity([12,13])
    verify=redirect(mon.verify)
    for a in ['000','001']:verify(e,a)
    return e['unit']
def schedule():
    plan=read(D/'design.json')
    assert all(digest(D/p)==h for p,h in plan['files'].items())
    assert not (R/'raw').exists()
    if (R/'design.json').exists():
        assert not (R/'setup_before_path_check.json').exists()
        (R/'design.json').rename(R/'setup_before_path_check.json')
    (R/'checked').mkdir(parents=True,exist_ok=True)
    save('retest/design.json',dict(cases=plan['cases'],arms=['000','001'],limit=931,history='diagnostics',
         created=rm.now(),source=plan['source'],parent=digest(D/'design.json'),script=digest(Path(__file__))))
    # The main jobs bind one case per core. Assign at most one retest to each
    # newly released core, after all main jobs have been dispatched.
    queue=list(plan['cases']);pool=ProcessPoolExecutor(6);audit=ProcessPoolExecutor(2)
    active={};occupied=set();checks=[]
    while queue or active:
        lines=(D/'run_matrix.log').read_text(encoding='utf8').splitlines()
        done=any(' complete ' in l for l in lines)
        starts=[s.split() for s in lines if ' start ' in s and len(s.split())==5]
        finished={tuple(s.split()[2:4]) for s in lines if ' done ' in s}
        if len(starts)==60 or done:
            busy={int(v[-1]) for v in starts if tuple(v[2:4]) not in finished}
            for cpu in sorted(set(range(12))-busy-occupied):
                if not queue:break
                e=queue.pop(0);occupied.add(cpu)
                active[pool.submit(run_pair,e,cpu)]=e
        for task,e in list(active.items()):
            if task.done():
                assert task.result()==e['unit']
                checks.append(audit.submit(check,e));del active[task]
        if queue or active:time.sleep(6)
    for job in as_completed(checks):print('verified',job.result(),flush=True)
    pool.shutdown();audit.shutdown()
    print(rm.now(),'complete',flush=True)
if __name__=='__main__':
    multiprocessing.freeze_support()
    schedule()

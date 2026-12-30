"""Run the 60 frozen short inputs with the experiment's common closed-loop gate."""
import argparse
import collections
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import OUT,P0,R,hashbytes,inputs,part,psutil,read,write
from feedback import SOURCE,lr_feedback,tr_feedback,validate

LIMIT = 300


class Buffered:
    def __init__(self,tr):
        self.N,self.positions,self.r = tr.N,tr.positions,tr.r
        self.graphs = [tr.adjacency(t) for t in range(LIMIT+1)]

    def adjacency(self,t):
        return self.graphs[t]


def run_item(entry,cpu):
    u = entry['unit']
    path = OUT/'closed_raw'/u
    shortname = u.rsplit('-L',1)[0]
    r, = [r for r in inputs.rows if r['id']==shortname]
    c = tuple(entry['constraint'])
    g,h,_ = inputs.start(r,c)
    tr = Buffered(inputs.trace(r))
    order = ('LRc','TRrs') if (entry['index']+entry['block'])%2 else ('TRrs','LRc')
    print('start',cpu,u,flush=True)
    for arm in order:
        raw = (tr_feedback if arm=='TRrs' else lr_feedback)(tr,r,c,u,g,h,LIMIT)
        validate(raw,tr.N,LIMIT,part(zip(g,h)))
        write(path/(arm+'.json.gz'),dict(**raw,unit=u,arm=arm,cpu=cpu,order=order,
                    N=tr.N,motion=r['mobility'],block=r['block'],constraint=c,
                    input_trace_sha256=entry['trace_sha256'],
                    input_start_sha256=entry['start_sha256'], initial=part(zip(g,h))))
        print('done',cpu,u,arm,len(raw['calls']),round(raw['elapsed'],2),flush=True)
    write(path/'complete.json',dict(cpu=cpu,order=order))


def worker(cpu,jobs):
    psutil.Process().cpu_affinity([cpu])
    assert psutil.Process().cpu_affinity()==[cpu]
    for entry in jobs:
        if not (OUT/'closed_raw'/entry['unit']/'complete.json').exists():
            run_item(entry,cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cores',nargs='+',type=int,default=(10,11,12,13))
    args=parser.parse_args()
    cores=tuple(args.cores)
    assert len(set(cores))==len(cores) and set(cores)<=set(psutil.Process().cpu_affinity())
    registry = read(P0/'units.json')
    assert len(registry)==len(set(x['unit'] for x in registry))==60
    weights=[]
    for entry in registry:
        raw=read(P0/'raw'/entry['unit']/'fairness.json.gz')
        weight=sum(e['wall_s'] for e in raw['producers']['TRrs'])+3
        weights.append((weight,entry['index'],entry))
    load=collections.Counter()
    lanes={c:[] for c in cores}
    for cost,i,entry in sorted(weights,reverse=True):
        cpu=min(cores,key=load.__getitem__)
        lanes[cpu].append(entry)
        load[cpu]+=cost
    write(OUT/'closed_design.json',dict(cases=registry,original=inputs.sha(R.MQR.__file__),
           experiment_controller=hashbytes(SOURCE.encode()),cores=cores,
           lanes={cpu:[x['unit'] for x in entries] for cpu,entries in lanes.items()},
           max_ticks=LIMIT,conditions=['TRrs','LRc']))
    begin=perf_counter()
    with ProcessPoolExecutor(max_workers=len(cores)) as pool:
        jobs=[pool.submit(worker,cpu,entries) for cpu,entries in lanes.items()]
        for f in jobs:
            f.result()
    print('closed complete',round(perf_counter()-begin,2),flush=True)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()


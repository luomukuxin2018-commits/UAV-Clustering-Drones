from local import *
import copy
def run_gate(r,c,arm):
    n=r['N'];u=uid(r,c);tr=trace(r);L,U,H=c;out=ROOT/'gate'/u/(arm+'.json')
    b=load(ROOT/'dynamic'/u/'start.json');g,h=b['groups'],b['heads']
    obj=R.make_arms(dict(unit=u,N=n,L=L,U=U,H=H),arm)
    obj.init_from(g,h,R.context(tr,1,*c));old=list(zip(g,h))
    rec=R.X.Recorder(n,*c,301);rejected=0;pending=None;events=[];cost=0;copy_s=0;up=0
    def score(chk,part):return sum(len(gs) for gs,hd in part if chk.head_ok(gs,hd))
    for t in range(1,301):
        chk=R.Checker(tr.adjacency(t),*c)
        if pending is not None and t>=pending[0]:
            _,cand,new=pending
            s=clock();before=score(chk,old);after=score(chk,new)
            if after>=before:
                old=new;obj=cand;up+=int(after>before)
            else:rejected+=1
            cost+=clock()-s;pending=None
            events[-1].extend([before,after])
        rec.add(t,chk,old,n,n)
        if t<300 and pending is None:
            a=clock();cand=copy.deepcopy(obj);copy_s+=clock()-a
            v,_=R.step_time(cand,R.context(tr,t,*c))
            new=R.snapshot(cand)
            pending=t+max(1,math.ceil(v)),cand,new
            events.append([t,v])
    stats=rec.summary(None)
    assert all(len(e)==2 or e[2]<=e[3] or rec.rows[e[0]+max(1,math.ceil(e[1]))-1]['served']==e[2] for e in events)
    dump(out,dict(unit=u,arm=arm,N=n,motion=r['mobility'],A=stats['A_node']*100,migration=stats['changed_per_tick'],nreject=rejected,improved=up,check_s=cost,copy_s=copy_s,events=events,served=[a['served'] for a in rec.rows],cpu=psutil.Process().cpu_affinity()))
def unit(k,arm):
    import multiprocessing
    ix=(multiprocessing.current_process()._identity[-1]-1)%4
    psutil.Process().cpu_affinity([[0,1,2,12][ix]])
    r,c=sample()[k];u=uid(r,c)
    if (ROOT/'gate'/u/(arm+'.json')).exists():return
    try:
        run_gate(r,c,arm);print(k,arm,flush=True)
    except Exception:
        dump(ROOT/'gate'/u/(arm+'.failure.json'),dict(error=traceback.format_exc()))
if __name__=='__main__':
    todo=list(range(30))
    with ProcessPoolExecutor(4) as pool:
        jobs=[]
        until=clock()+1500
        while todo and clock()<until:
            ready=[i for i in todo if (ROOT/'dynamic'/uid(*sample()[i])/'start.json').exists()]
            for i in sorted(ready,key=lambda z:-sample()[z][0]['N']):
                todo.remove(i)
                for a in ['O3s','Vs','O1s','LRc','O2s']:jobs.append(pool.submit(unit,i,a))
            if todo:time.sleep(10)
        for job in as_completed(jobs):job.result()
    print('unavailable',todo)

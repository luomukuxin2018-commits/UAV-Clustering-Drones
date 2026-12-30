"""Local supplement. Load the submitted controller from its source, instrument only a private function.
Parts of the new experiment relevant to installation decisions and timing are explicit replacements.
Use -B. No project modules are written to disk.
"""
from base import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import inspect,collections,random,traceback,platform,scipy,gzip
from time import perf_counter as clock
warnings.filterwarnings('ignore',message='Unrecognized options detected')
class Timer:
    def __init__(self,full,extra):
        self.full=full;self.extra=extra;self.seg=collections.defaultdict(float)
        self.spare=0.;self.rows=[];self.impact=0;self.charged=0.;self.fallback=0
    def begin(self):self.t=clock();self.row=collections.defaultdict(float)
    def mark(self,name):
        now=clock();v=now-self.t;self.t=now
        self.row[name]+=v;self.seg[name]+=v
        if name not in ('solver','metric'):self.spare+=v
    def delay(self,v):
        q=self.spare if self.full else 0.
        self.charged+=q;self.spare=0.
        d=max(1,math.ceil(v+q+self.extra))
        self.impact+=int(d!=max(1,math.ceil(v)))
        return d
    def finish(self,idle):
        self.mark('other')
        self.rows.append(dict(self.row))
        if idle:self.spare=0.
def instrument():
    s=inspect.getsource(R.MQR.run_q47)
    def edit(a,b,num=1):
        nonlocal s
        assert s.count(a)==num,(a,s.count(a))
        s=s.replace(a,b)
    edit('skip_cached, trig, restart):','skip_cached, trig, restart, meter, gate):')
    edit('        chk = checker(a, L, U, H)','        meter.begin()\n        chk = checker(a, L, U, H)')
    edit('        # 1 settle','        meter.mark("topology")\n        # 1 settle')
    edit("                job['rest'] = sorted(job['rest'] + [v for g in bad_r for v in g])","                if gate != 'none': job['rest'] = sorted(job['rest'] + [v for g in bad_r for v in g])")
    edit("                job['new_groups'] = [g for g, ok in zip(job['new_groups'], ok_r) if ok]","                if gate != 'none': job['new_groups'] = [g for g, ok in zip(job['new_groups'], ok_r) if ok]")
    edit('            elif not all(ok_new):',"            elif not all(ok_new) and gate == 'all':")
    edit('                    heads[next_id] = chk.best_head(g)[1]',"""                    best=chk.best_head(g)
                    if best is None:
                        assert gate!='all'
                        meter.fallback+=1
                        head=job['old_heads_by_group'][tuple(g)]
                        assert head in g
                        heads[next_id]=head
                    else: heads[next_id]=best[1]""")
    edit('        # 2 head changes','        meter.mark("settle")\n        # 2 head changes')
    edit('        # 3 record','        meter.mark("head")\n        # 3 record')
    edit('        if on_tick is not None: on_tick(t, a, chk, real_clusters())','        if on_tick is not None: on_tick(t, a, chk, real_clusters())\n        meter.mark("metric")')
    edit('        # 4 regions','        meter.mark("damage")\n        # 4 regions')
    edit('            free_bad = [i for i in bad if ids[i] not in locked]','            meter.mark("split")\n            free_bad = [i for i in bad if ids[i] not in locked]')
    for spaces in (12,16):
        pad=' '*spaces
        a='\n'+pad+'start = time.perf_counter(); c0 = time.process_time()'
        edit(a,'\n'+pad+'meter.mark("region")'+a)
        a='\n'+pad+'wall = time.perf_counter() - start; cpu = time.process_time() - c0'
        edit(a,a+'\n'+pad+'meter.mark("solver")')
    edit('delay = max(1, math.ceil(w_scale * v))','delay = meter.delay(w_scale * v)',2)
    edit("            rb_log.append(dict(t_launch=t,", """            pending[-1]['old_heads_by_group']={tuple(g):int(pair[1]) for g,pair in zip(new_groups,out['groups'])}
            rb_log.append(dict(t_launch=t,""")
    edit('                locked.update(rids)',"""                if gs is not None:
                    pending[-1]['old_heads_by_group']={tuple(g):int(nodes[h]) for g,h in zip(new_groups,hs)}
                locked.update(rids)""")
    edit('        ticks.append(tick)','        ticks.append(tick)\n        meter.finish(busy_until<=t)')
    gl=vars(R.MQR).copy()
    exec(compile(s,'<R1-local-instrumented>','exec'),gl)
    return gl['run_q47'],s
run_local,source=instrument()
def boot(tr,u,c):
    n=tr.N; a=tr.adjacency(1);cap=R.start_caps(n);L,U,H=c
    b=clock();e=R.LL.lifetimes(tr.positions,1,tr.r,a,10)
    g,h,_,_=R.LL.start_life(a,tr.positions[1],e,L,U,H,n,u,R.NAMESPACE,cap,10)
    chk=R.Checker(a,*c);assert all(chk.head_ok(i,j) for i,j in zip(g,h))
    return [sorted(map(int,i)) for i in g],list(map(int,h)),clock()-b
def execute(tr,r,c,u,init,arm,limit=300,extra=0):
    n=tr.N;g,h,ts=init;L,U,H=c
    rec=R.X.Recorder(n,*c,limit+1)
    begin=1+math.ceil(ts) if arm=='cold' else 1
    def record(t,a,chk,clusters):rec.add(t,chk,clusters,n,n)
    for t in range(1,begin):record(t,None,None,[])
    assert begin<=limit
    check=R.Checker(tr.adjacency(begin),*c)
    initial_valid=sum(len(i) for i,j in zip(g,h) if check.head_ok(i,j))*100/n
    stats={};calls=[];steps=[];t0=clock()
    if arm in ['TRrs','regionOff','none','full','cold','original']:
        meter=Timer(arm in ['full','cold'],extra)
        def restart(a,xy,t):
            return R.R0m.start(a,xy,*c,n,f'{u}-t{t}',R.NAMESPACE,dict(R.start_caps(n),T=R.CONFIG['arms']['TRrs']['T'][str(n)]))
        cfg=R.CONFIG['arms']['TRrs']
        kw=dict(L=L,U=U,H=H,gamma=R.gamma_of(r),clk=R.Clock('measure'),repair=cfg['repair'],zero_latency=False,t_first=begin,t_last=limit,on_tick=record,rule_g=cfg['rule_g'],region_budget=cfg['region_budget'],life=dict(positions=tr.positions,r=tr.r,horizon=10),restart=restart,**R.arm_options('TRrs'))
        gate={'regionOff':'global','none':'none'}.get(arm,'all')
        fun=R.MQR.run_q47 if arm=='original' else run_local
        if arm!='original':kw.update(meter=meter,gate=gate)
        obj,calls,ticks=fun(tr.adjacency,lambda t:tr.positions[t],n,g,h,R.unit_seed(u),**kw)
        assert all(rec.rows[t-begin+begin-1]['served']==ticks[t-begin]['available_nodes'] for t in range(begin,limit+1))
        costs=[sum(v for k,v in row.items() if k not in ('solver','metric')) for row in meter.rows]
        stats=dict(segments=dict(meter.seg),controller_s=sum(costs),p95_ms=float(np.quantile(costs,.95)*1000) if costs else 0,charged=meter.charged,shift=meter.impact,restored_head=meter.fallback,launched=len(calls),reject=obj['reject_illegal'],rebuilds=obj['rebuilds']['installed'],rebuild_bad=sum((a.get('n_rejected_clusters') or 0) for a in calls),solver_s=sum(a['wall_s'] for a in calls),over10=sum(a['t_release']-a['t_launch']>10 for a in calls))
        steps=[{k:a.get(k) for k in ('kind','t_launch','t_release','outcome','delay','v_s','n_new_illegal','n_rejected_clusters')} for a in calls]
        if arm=='TRrs':
            assert all(a['delay']==max(1,math.ceil(a['v_s']+extra)) for a in calls)
    elif arm in ('Rf64','Rp10'):
        cfg=R.CONFIG['arms'][arm]
        def restart(a,xy,t):
            return R.R0m.start(a,xy,*c,n,f'{u}-t{t}',R.NAMESPACE,dict(R.start_caps(n),T=cfg['T'][str(n)]))
        fun=R.MQS if arm=='Rf64' else R.MQP
        obj,calls,ticks=fun.run_q44(tr.adjacency,lambda t:tr.positions[t],n,g,h,R.unit_seed(u),restart=restart,L=L,U=U,H=H,gamma=R.gamma_of(r),clk=R.Clock('measure'),repair=cfg['repair'],zero_latency=False,t_first=begin,t_last=limit,on_tick=record,rule_g=cfg['rule_g'],region_budget=30,**R.arm_options(arm))
        stats=dict(solver_s=sum(a['wall_s'] for a in calls),launched=len(calls))
    else:
        name='LRc' if arm=='LRgate' else arm
        obj=R.make_arms(dict(unit=u,N=n,L=L,U=U,H=H),name)
        obj.init_from(g,h,R.context(tr,begin,*c))
        installed=list(zip(g,h)); pending=None;redo=bad=tries=0;compute=0.
        for t in range(begin,limit+1):
            chk=R.Checker(tr.adjacency(t),*c)
            if pending and pending[0]<=t:
                installed=pending[1];pending=None
                if arm=='LRgate':
                    # Only the failed groups lose members. Synchronize the actual LRc state before the next step.
                    for key,(group,head) in list(obj.cl.items()):
                        tries+=1
                        if not chk.head_ok(group,head):
                            best=chk.best_head(group)
                            if best is None:del obj.cl[key];bad+=1
                            else:obj.cl[key]=(group,best[1]);redo+=1
                    installed=R.snapshot(obj)
            record(t,None,chk,installed)
            if pending is None and t<limit:
                v,_=R.step_time(obj,R.context(tr,t,*c));compute+=v
                pending=t+max(1,math.ceil(v+extra)),R.snapshot(obj)
                steps.append([t,v])
        stats=dict(solver_s=compute,filtered=bad,reheaded=redo,groups=tries,launched=len(steps))
    duration=clock()-t0
    assert [z['t'] for z in rec.rows]==list(range(1,limit+1))
    pct=rec.served[1:].mean(1)*100
    summ=rec.summary(None)
    assert abs(summ['A_node']*100-pct.mean())<1e-9
    return dict(arm=arm,unit=u,N=n,motion=r['mobility'],start_s=ts,begin=begin,entry=initial_valid,A=pct.mean(),A30=pct[:30].mean(),A60=pct[:60].mean(),migration=summ['changed_per_tick'],duration=duration,cpu=psutil.Process().cpu_affinity(),stats=stats,served=[x['served'] for x in rec.rows],steps=steps)
def runjob(k,cpus,tag):
    psutil.Process().cpu_affinity([cpus[k%len(cpus)]])
    for idx in range(k,len(sample()),len(cpus)):
        r,c=sample()[idx];u=uid(r,c);tr=trace(r)
        d=ROOT/tag/u;d.mkdir(exist_ok=True,parents=True)
        gs,hs,hist=start(r,c)
        if not (d/'start.json').exists():
            g,h,ts=boot(tr,u,c)
            dump(d/'start.json',dict(groups=g,heads=h,duration=ts,agreement=(g==gs and h==hs),historical=hist))
        z=load(d/'start.json')
        init=z['groups'],z['heads'],z['duration']
        arms=['TRrs','regionOff','none','full','cold','LRc','LRgate','O1s','O2s','O3s','Vs','Rp10']
        random.Random(20261221+idx).shuffle(arms)
        for arm in arms:
            if (d/(arm+'.json')).exists():continue
            try:
                o=execute(tr,r,c,u,init,arm)
                dump(d/(arm+'.json'),o)
                print(time.strftime('%H:%M:%S'),idx,arm,round(o['duration'],2),flush=True)
            except Exception:
                (d/(arm+'.err')).write_text(traceback.format_exc(),encoding='utf8')
                print('error',idx,arm,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        r,c=sample()[0];tr=trace(r);u=uid(r,c);p=start(r,c)
        for arm in ['original','TRrs','regionOff','none','full','cold','LRc','LRgate','O1s','O2s','O3s','Vs','Rp10']:
            a=execute(tr,r,c,u,p,arm,30);print(arm,a['A'],a['duration'])
    if sys.argv[1]=='run':
        cpus=[4,5,6,7,8,9,10,11]
        dump(ROOT/'local_env.json',dict(cpus=cpus,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),script=sha(__file__),original=sha(R.MQR.__file__),instrumented=hashlib.sha256(source.encode()).hexdigest(),date=time.strftime('%Y-%m-%d %H:%M:%S')))
        with ProcessPoolExecutor(len(cpus)) as pool:
            jobs=[pool.submit(runjob,k,cpus,'dynamic') for k in range(len(cpus))]
            for job in as_completed(jobs):job.result()

"""Instrumentation regression, never used in measured results. Same deterministic zero-cost clock for
both entries, original inputs, 60 ticks. Compare actual member sets and heads, and event sequences."""
from local import *
from concurrent.futures import ProcessPoolExecutor
def check(ix):
    psutil.Process().cpu_affinity([[7,11][ix%2]])
    r,c=sample()[ix];tr=trace(r);u=uid(r,c);g,h,_=start(r,c)
    n=tr.N;cfg=R.CONFIG['arms']['TRrs']
    def restart(a,xy,t):
        return R.R0m.start(a,xy,*c,n,f'{u}-t{t}',R.NAMESPACE,dict(R.start_caps(n),T=cfg['T'][str(n)]))
    pair=[]
    for variant in ('reference','instrumented'):
        states=[]
        def record(t,a,chk,cl):
            states.append((t,tuple(sorted((tuple(sorted(m)),h) for m,h in cl))))
        kw=dict(L=c[0],U=c[1],H=c[2],gamma=R.gamma_of(r),clk=R.Clock('det'),repair=cfg['repair'],zero_latency=False,t_first=1,t_last=60,on_tick=record,rule_g=cfg['rule_g'],region_budget=cfg['region_budget'],life=dict(positions=tr.positions,r=tr.r,horizon=10),restart=restart,**R.arm_options('TRrs'))
        fn=R.MQR.run_q47
        if variant=='instrumented':
            kw.update(gate='all',meter=Timer(False,0));fn=run_local
        result,calls,ticks=fn(tr.adjacency,lambda t:tr.positions[t],n,g,h,R.unit_seed(u),**kw)
        events=[(a['t_launch'],a['t_release'],a['outcome'],a['kind'],a['region_ids']) for a in calls]
        pair.append((states,events))
    assert len(states)==60 and pair[0]==pair[1]
    return dict(unit=u,ticks=len(states),jobs=len(events),matched=True)
if __name__=='__main__':
    # The leading layout of each motion and size, block 0.
    with ProcessPoolExecutor(2) as ex:
        out=list(ex.map(check,[0,15,5,20,10,25]))
    dump(ROOT/'check_driver.json',out)

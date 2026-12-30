from base import *
from collections import Counter
def ci(a):return np.quantile(a,[.025,.975]).tolist()
def static():
    e=list(csv.DictReader((ROOT/'exact.csv').read_text(encoding='utf-8-sig').splitlines()))
    assert len(e)==120 and len({(a['graph'],a['arm']) for a in e})==120
    g=load(ROOT/'greedy.json');t=load(ROOT/'test_q21_output.json')
    assert t['all_passed'] and g['all_pass']
    for a in e:
        if int(a['found']):assert int(a['feasible']) and int(a['best'])>=int(a['optimum'])
    res=[]
    for arm in ['J1','J2','J3','J4','GR']:
        res.append(dict(arm=arm,**{k:sum(int(r[k]) for r in e if r['arm']==arm) for k in ['feasible','n_verified','found','attained']}))
    table('exact_summary.csv',res)
def stress():
    o=[];v=[]
    pp=sorted((ROOT/'stress').iterdir());assert len(pp)==6
    ages=[]
    for p in pp:
        info=load(p/'info.json')
        assert info['trace_sha']==sha(p/'input.npz')
        change='shield' if 'holes' in p.name else 'smooth'
        for arm in ['TRrs','LRc','Rp10']:
            for case,length in [('long',1200),(change,300),*([('wait',300),('control',300)] if arm!='Rp10' else [])]:
                j=load(p/(case+'_'+arm+'.json'))
                pct=np.array(j['served'])*100/j['N']
                assert len(pct)==length and abs(j['A']-pct.mean())<1e-8
                w=pct.reshape(-1,300).mean(1)
                o.append(dict(trace=p.name,case=case,arm=arm,length=length,A=j['A'],migration=j['migration'],**{'seg'+str(i+1):w[i] if i<len(w) else '' for i in range(4)}))
            if arm=='Rp10':continue
            for case in ['sync','lag','lost']:
                j=load(ROOT/'telemetry'/p.name/(arm+'_'+case+'.json'))
                assert len(j['served'])==300 and abs(j['A']-np.mean(j['served']))<1e-8
                v.append(dict(trace=p.name,case=case,arm=arm,A=j['A'],estimated=j['stats']['visible_A'],migration=j['migration'],age=np.mean(j['ages']),max_age=max(j['ages'])))
    table('stress.csv',o);table('telemetry.csv',v)
    sums=[]
    for data in [o,v]:
        for arm,case in sorted(set((a['arm'],a['case']) for a in data)):
            sub=[a for a in data if a['arm']==arm and a['case']==case]
            ref={'wait':'control','lost':'sync','lag':'sync','smooth':'control','shield':'control'}.get(case)
            if arm=='Rp10' and ref=='control':ref='long'
            diffs=[]
            if ref:
                for a in sub:
                    b=next(x for x in data if x['arm']==arm and x['case']==ref and x['trace']==a['trace'])
                    diffs.append(a['A']-b.get('seg1',b['A']))
            result=dict(arm=arm,condition=case,n=len(sub),A=np.mean([a['A'] for a in sub]),migration=np.mean([a['migration'] for a in sub]),reference=ref or '',diff=np.mean(diffs) if diffs else '',minimum_diff=min(diffs) if diffs else '',maximum_diff=max(diffs) if diffs else '')
            for key in ['seg1','seg2','seg3','seg4','estimated','age','max_age']:
                a=[r[key] for r in sub if r.get(key,'')!='']
                result[key]=(max(a) if key=='max_age' else np.mean(a)) if a else ''
            sums.append(result)
    table('stress_summary.csv',sums)
    for row in sums:print(' '.join(str(round(x,4)) if isinstance(x,float) else str(x) for x in row.values()))
def dynamic():
    assert load(ROOT/'local_env.json')['script']==sha(ROOT/'local.py')
    cfg=load(ROOT/'sample.json')
    assert len(set(cfg))==30
    rng=np.random.default_rng(20261221)
    allrows=[];ctr=[];checks=[];baseline=['TRrs','regionOff','none','full','cold','LRc','LRgate','O1s','O2s','O3s','Vs','Rp10']
    extra=['LRc','O1s','O2s','O3s','Vs']
    for r,c in sample():
        u=uid(r,c);assert u in cfg
        z=load(ROOT/'dynamic'/u/'start.json')
        met=dict(unit=u,motion=r['mobility'],N=r['N'],layout=r['family'],degree=r['target_degree'],constraint=','.join(map(str,c)))
        native=sorted(tuple([tuple(g),h]) for g,h in zip(*start(r,c)[:2]))
        same=sorted((tuple(g),h) for g,h in zip(z['groups'],z['heads']))==native
        checks.append(dict(**met,start_s=z['duration'],same_as_paper_order=z['agreement'],same_sets_heads=same))
        for arm in baseline+['guard_'+a for a in extra]:
            guard=arm.startswith('guard_');a=arm.split('_')[-1]
            p=ROOT/('gate' if guard else 'dynamic')/u/(a+'.json')
            j=load(p);assert j['unit']==u and j['arm']==a
            pct=np.array(j['served'])*100/r['N']
            assert pct.shape==(300,) and abs(pct.mean()-j['A'])<1e-9 and pct.min()>=0 and pct.max()<=100
            if arm=='cold':
                assert j['begin']==1+math.ceil(z['duration']) and (pct[:j['begin']-1]==0).all()
            if not guard:assert j['start_s']==z['duration']
            ev=j['events'] if guard else j['steps'] if a in extra or a=='LRgate' else []
            allrows.append(dict(**met,arm=arm,A=pct.mean(),A30=pct[:30].mean(),A60=pct[:60].mean(),migration=j['migration'],rejected=j.get('nreject',''),checks_s=j.get('check_s',''),copy_s=j.get('copy_s',''),n_steps=len(ev),max_step_s=max([e[1] for e in ev],default=0),cpu=j['cpu'][0]))
            if arm not in baseline[:5]:continue
            st=j['stats'];s=st['segments']
            assert abs(sum(v for k,v in s.items() if k not in ('metric','solver'))-st['controller_s'])<1e-5
            # The timer starts AFTER reading the trace graph. Identify the entire uncategorized
            # remainder separately; include it in the conservative wall total except the metric recorder.
            remainder=j['duration']-sum(s.values())
            assert remainder>=-1e-6 and s.get('solver',0)>=st['solver_s']-1e-6
            inclusive=j['duration']-s.get('metric',0)
            assert abs(st['controller_s']+s.get('solver',0)+remainder-inclusive)<1e-5
            assert inclusive>=st['controller_s']+st['solver_s']-1e-6
            ctr.append(dict(**met,arm=arm,solver=st['solver_s'],controller=st['controller_s'],outer_wall=j['duration'],untagged_with_input=remainder,recorder=s.get('metric',0),solver_timer_delta=s.get('solver',0)-st['solver_s'],inclusive=inclusive,total=st['solver_s']+st['controller_s'],ctrl_ms=st['controller_s']*1000/300,ctrl_p95=st['p95_ms'],**{k:s.get(k,0) for k in ['topology','settle','head','damage','split','region','other']},**{k:st[k] for k in ['charged','shift','restored_head','launched','reject','rebuilds','rebuild_bad','over10']}))
    table('local_units.csv',allrows);table('timing_units.csv',ctr);table('local_starts.csv',checks)
    def summ(data,keys,groupnames):
        o=[]
        for key in sorted({tuple(r[j] for j in groupnames) for r in data}):
            sel=[r for r in data if tuple(r[j] for j in groupnames)==key]
            o.append(dict(**dict(zip(groupnames,key)),samples=len(sel),**{k:np.mean([r[k] for r in sel]) for k in keys}))
        return o
    table('local_means.csv',summ(allrows,['A','A30','A60','migration'],['motion','arm']))
    table('timing.csv',summ(ctr,list(ctr[0])[7:],['motion','N','arm']))
    table('start_timing.csv',summ(checks,['start_s','same_sets_heads'],['motion','N']))
    tab=[]
    for motion in ['M1','M2']:
        by={(o['unit'],o['arm']):o for o in allrows if o['motion']==motion}
        ids=[[u for u in cfg if ('-'+motion.lower()+'-n'+str(n)+'-') in u] for n in [100,200,400]]
        assert [len(a) for a in ids]==[5]*3
        ix=rng.integers(5,size=(3,10000,5))
        for a,b in [('TRrs','regionOff'),('TRrs','none'),('full','TRrs'),('cold','full'),('TRrs','Rp10'),('LRgate','LRc'),('TRrs','LRgate'),*[(k,j) for j in extra for k in ['TRrs','none','guard_'+j]],*[(k,'guard_'+j) for j in extra for k in ['TRrs','none']]]:
            for metric in ['A','A30','A60','migration']:
                d=np.array([[by[u,a][metric]-by[u,b][metric] for u in sub] for sub in ids])
                rep=np.mean([x[i].mean(1) for x,i in zip(d,ix)],axis=0)
                lo,hi=ci(rep)
                tab.append(dict(motion=motion,left=a,right=b,metric=metric,delta=d.mean(),lo=lo,hi=hi,positive=int((d>1e-8).sum()),negative=int((d< -1e-8).sum()),min=d.min(),max=d.max()))
    table('local_pairs.csv',tab)
    print('dynamic',len(allrows),'unchanged initial sets',sum(x['same_sets_heads'] for x in checks),'max baseline delay',max(o['max_step_s'] for o in allrows))
    for o in tab:
        if o['metric']=='A' and o['right'] in ['none','TRrs','full','regionOff','guard_LRc','Rp10']:print(o['motion'],o['left'],o['right'],[round(o[k],4) for k in ['delta','lo','hi']])
if __name__=='__main__':
    for name in sys.argv[1:]:dict(static=static,stress=stress,dynamic=dynamic)[name]()

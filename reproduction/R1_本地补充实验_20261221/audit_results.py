"""Final cross-checks and supplementary aggregates. Does not re-run algorithms."""
from base import *
from collections import defaultdict
def checkdata():
    agg=[]
    for m in ['M1','M2']:
        for a in ['TRrs','regionOff','none','full','cold']:
            vals=[]
            for r,c in sample():
                if r['mobility']!=m:continue
                j=load(ROOT/'dynamic'/uid(r,c)/(a+'.json'))
                st=j['stats'];n=r['N'];steps=j['steps']
                assert len(steps)==st['launched'] and len(j['served'])==300
                assert all(s['t_launch']<s['t_release'] for s in steps)
                assert sum(s['outcome']=='reject_illegal' for s in steps)==st['reject']
                if a in ['none','regionOff']:assert st['reject']==0
                if a in ['TRrs','regionOff','none']:assert st['shift']==0
                for key,w in [('A30',30),('A60',60),('A',300)]:
                    assert abs(np.mean(j['served'][:w])*100/n-j[key])<1e-7
                actual_releases=[s for s in steps if s['outcome']=='installed']
                unhealthy=sum(s['n_new_illegal'] or 0 for s in actual_releases)
                if a in ['TRrs','full','cold']:assert unhealthy==0
                vals.append([st['launched'],st['shift'],st['rebuilds'],st['reject'],st['rebuild_bad'],unhealthy,st['restored_head'],st['solver_s'],st['controller_s'],st['charged'],st['over10']])
            count=np.sum(vals,axis=0)
            agg.append(dict(motion=m,arm=a,**dict(zip('calls shift rebuilt veto filtered_or_flagged installed_illegal fallback_heads solver_s controller_s charged_s over10'.split(),count))))
    table('timing_counts.csv',agg)
    rows_check=[]
    for m in ['M1','M2']:
        for a in ['LRc','O1s','O2s','O3s','Vs']:
            data=[]
            for r,c in sample():
                if r['mobility']!=m:continue
                u=uid(r,c);q=load(ROOT/'gate'/u/(a+'.json'))
                original=load(ROOT/'dynamic'/u/(a+'.json'))
                events=q['events'];steps=original['steps']
                bad=sum(1 for e in events if len(e)==4 and e[-1]<e[-2])
                assert bad==q['nreject']
                for event in events:
                    if len(event)<4:continue
                    tick=event[0]+max(1,math.ceil(event[1]))
                    assert q['served'][tick-1]==max(event[-2:])
                assert original['served'][0]==q['served'][0]
                data.append([len(events),bad,int(bad==299),sum(e[1]>1 for e in events),sum(e[1]>1 for e in steps),q['A'],original['A'],q['migration'],q['check_s'],q['copy_s']])
            ar=np.array(data)
            rows_check.append(dict(motion=m,arm=a,**dict(zip('events rejected frozen slow_guard slow_original'.split(),ar[:,:5].sum(0).astype(int))),**dict(zip('A_guard A_native migration_guard gate_s state_s'.split(),ar[:,5:].mean(0)))))
    table('gate_diagnostics.csv',rows_check)
def harddata():
    arr=[]
    for r in manifest['rows']:
        if not R.excluded(r):continue
        f=ROOT/'hard'/r['id'];q=load(f/'bounds.json')
        base=dict(motion=r['mobility'],seed=r['block'])
        cap=np.array(q['cap']);small=np.array(q['small'])
        assert cap.shape==(300,3) and np.all(cap<=100-small+1e-8)
        for i,c in enumerate(cons):
            for method in (['TRrs','LRc','Rp10'] if i==1 else ['bound_only']):
                a=dict(**base,L=c[0],U=c[1],H=c[2],upper=cap[:,i].mean(),small_lost=small[:,i].mean(),arm=method,A='',migration='',gap='',boot_s='')
                if i==1:
                    j=load(f/(method+'.json'))
                    assert len(j['served'])==300
                    assert np.all(np.array(j['served'])/4<=cap[:,i]+1e-8)
                    a.update(A=j['A'],migration=j['migration'],gap=cap[:,i].mean()-j['A'],boot_s=j['start_s'])
                arr.append(a)
    assert len(arr)==30
    table('hard_cases.csv',arr)
    for m in ['M1','M2']:
        for a in ['TRrs','LRc','Rp10']:
            print(m,a,[round(np.mean([r[k] for r in arr if r['motion']==m and r['arm']==a]),4) for k in ('upper','small_lost','A','migration','gap','boot_s')])
def audit():
    src=Q/'server_pull/all'
    names=['multisite_q47w.py','multisite_q44p.py','q64run.py','metrics.py','lifelib.py','traces.py','methods.py','localrule.py','samestart.py','q41lib.py','r0.py','vmasc.py','config.json']
    controller={name:sha(Q/name) for name in names}
    assert all(sha(src/k)==v for k,v in controller.items())
    assert sha(ROOT/'local.py')==load(ROOT/'local_env.json')['script']
    for m in ('dynamic','gate','hard','stress','telemetry'):
        assert not list((ROOT/m).rglob('*.failure.json'))
        assert not list((ROOT/m).rglob('*.err'))
    assert all(r['matched'] for r in load(ROOT/'check_driver.json'))
    for f in ROOT.glob('*.md'):
        import re
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            assert (ROOT/link).exists(),(f,link)
    dump(ROOT/'code_sources.json',controller)
    files=sorted(f for f in ROOT.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt')
    (ROOT/'SHA256SUMS.txt').write_text(''.join(sha(f)+'  '+f.relative_to(ROOT).as_posix()+'\n' for f in files),encoding='utf8')
    print('verified',len(files),'files')
if __name__=='__main__':
    for op in sys.argv[1:]:{'dynamic':checkdata,'hard':harddata,'all':audit}[op]()

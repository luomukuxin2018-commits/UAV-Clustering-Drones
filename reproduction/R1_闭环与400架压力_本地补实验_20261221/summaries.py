"""Recompute trajectory-level coverage, migration, rejection and paired effects."""
import argparse
import csv
import itertools
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import OUT,P0,R,inputs,np,read,table,write

ARMS = ('TRrs','LRc')
PHASES = {'all':(1,1200),'pre':(1,300),'on1':(301,600),'on2':(601,900),
          'on':(301,900),'post':(901,1200),'activation30':(301,330),'withdrawal30':(901,930)}


def longest(values):
    return max((sum(1 for _ in run) for yes,run in itertools.groupby(values) if yes),default=0)


def percent(values,n):
    assert min(values)>=0 and max(values)<=n
    return sum(values)*100/(n*len(values))


def steps(frames,n):
    """Q64 overlap matching, excluding the empty transition before the first sample."""
    old = None
    prev_frame = None
    result = [(0,0)]
    for q in frames:
        if old is None:
            old=R.X.label(n,q)
        elif q == prev_frame:
            result.append((0,0))
        else:
            new=R.X.label(n,q)
            m=R.X.changes(*old,*new)
            result.append((m['changed'],m['head_changes']))
            old=new
        prev_frame=q
    return np.array(result)


def estimates(records,value,stage=()):
    assert records
    strata={}
    for row in records:
        strata.setdefault(tuple(row[k] for k in stage),[]).append(float(row[value]))
    rng=np.random.default_rng(6261221)
    draw,means=[],[]
    for key,group in sorted(strata.items()):
        a=np.array(group)
        draw.append(a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1))
        means.append(a.mean())
    lo,hi=np.quantile(np.mean(draw,axis=0), [.025,.975])
    a=np.array([x[value] for x in records])
    return dict(n=len(a),mean=np.mean(means),lo=lo,hi=hi,
                min=a.min(),max=a.max(),negative=int(sum(a<-1e-10)),
                tied=int(sum(abs(a)<=1e-10)),positive=int(sum(a>1e-10)))


def closed():
    previous = {}
    with (P0/'fairness_units.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['arm'] in ARMS and r['policy'] in ('native','components'):
                previous[r['unit'],r['arm'],r['policy']]=float(r['A'])
    cases=read(OUT/'closed_design.json')['cases']
    all_rows=[]
    pairs=[]
    kinds=[]
    assert len(cases)==60
    for spec in cases:
        unit=spec['unit']
        base={k:spec[k] for k in ('unit','motion','N','block','family','degree')}
        by={}
        for arm in ARMS:
            j=read(OUT/'closed_raw'/unit/(arm+'.json.gz'))
            assert len(j['served'])==300 and j['unit']==unit and j['N']==spec['N']
            assert j['input_start_sha256']==spec['start_sha256']
            assert j['input_trace_sha256']==spec['trace_sha256']
            calls,settled=j['calls'],j['installs']
            ch=steps(j['frames'],j['N'])
            outcomes=Counter(e['outcome'] for e in calls)
            blocked_ticks={e['t'] for e in settled if e['outcome']=='rejected'}
            member_frames=[tuple(tuple(g) for g,h in frame) for frame in j['frames']]
            unchanged=[a==b for a,b in itertools.pairwise(member_frames)]
            decisions=[d for event in settled for d in event['decisions']]
            row=dict(**base,arm=arm,cpu=j['cpu'],pair_order='-'.join(j['order']),
                  A=percent(j['served'],j['N']),A_first100=percent(j['served'][:100],j['N']),
                  A_last100=percent(j['served'][-100:],j['N']),
                  min_A=min(j['served'])*100/j['N'],
                  mean_migration=float(ch[1:,0].mean()),head_changes=float(ch[1:,1].mean()),
                  member_change_ticks=sum(not x for x in unchanged),
                  longest_no_change_transitions=longest(unchanged),
                  n_launches=len(calls),n_settled=len(settled),
                  n_partial=outcomes['partial'],n_rejected=outcomes['rejected'],
                  n_installed=outcomes['installed'],n_noop=outcomes['noop'],
                  n_failed=outcomes['failed'],n_cancelled=outcomes['cancelled'],
                  n_censored=outcomes['censored'],
                  rejected_components=sum(not d['accepted'] for d in decisions),
                  components=len(decisions),
                  longest_any_full_rejection_ticks=longest(t in blocked_ticks for t in range(1,301)),
                  total_task_wall_s=sum(e['wall_s'] for e in calls),
                  release_gt1=sum(e['t_release']>e['t_launch']+1 for e in calls),
                  release_gt10=sum(e['t_release']>e['t_launch']+10 for e in calls),
                  native_P0=previous[unit,arm,'native'],
                  external_P0=previous[unit,arm,'components'])
            assert sum(outcomes.values())==len(calls)
            by[arm]=row
            all_rows.append(row)
            for mechanism in sorted({e['kind'] for e in calls}):
                q=[e for e in calls if e['kind']==mechanism]
                o=Counter(e['outcome'] for e in q)
                kinds.append(dict(unit=unit,motion=spec['motion'],N=spec['N'],arm=arm,
                                  kind=mechanism,launched=len(q), **{f'n_{k}':o[k] for k in
                                  ('partial','rejected','installed','noop','failed','cancelled','censored')}))
        a,b=(by[k] for k in ARMS)
        assert a['cpu']==b['cpu'] and a['pair_order']==b['pair_order']
        pairs.append(dict(**base,TRrs=a['A'],LRc=b['A'],delta=a['A']-b['A'],
                          migration_delta=a['mean_migration']-b['mean_migration'],
                          previous_external_delta=a['external_P0']-b['external_P0'],
                          previous_native_delta=a['native_P0']-b['native_P0'],
                          TRrs_feedback_minus_previous=a['A']-a['external_P0'],
                          LRc_feedback_minus_previous=b['A']-b['external_P0']))
    table(OUT/'closed_units.csv',all_rows)
    table(OUT/'closed_calls_by_kind.csv',kinds)
    table(OUT/'closed_pairs.csv',pairs)
    effects=[]
    strata=[('all',pairs,('motion','N'))]
    for motion in ('M1','M2'):
        group=[a for a in pairs if a['motion']==motion]
        strata.append((motion,group,('N',)))
        for n in (100,200,400):
            strata.append((f'{motion}-{n}',[a for a in group if a['N']==n],()))
        for block in (0,1):
            strata.append((f'{motion}-block{block}',[a for a in group if a['block']==block],('N',)))
    for label,z,by in strata:
        for field in ('delta','migration_delta','previous_external_delta','previous_native_delta',
                      'TRrs_feedback_minus_previous','LRc_feedback_minus_previous'):
            effects.append(dict(stratum=label,metric=field,**estimates(z,field,by)))
    table(OUT/'closed_effects.csv',effects)


def stress():
    graph_rows=[]
    effect=[]
    signals=[]
    units=[]
    stress_cases=read(OUT/'stress_design.json')['cases']
    assert len(stress_cases)==12
    for motion,family,block in stress_cases:
        case=f'{motion}-{family}-b{block}'
        path=OUT/'stress_raw'/case
        assert (path/'complete.json').exists()
        graph=read(path/'graph.json.gz')
        assert inputs.sha(path/'input.npz')==graph['trace_sha256']
        timeline=graph['rows']
        assert len(timeline)==1201
        for row in timeline:
            assert row['strong']['edges']==row['base']['edges']-row['panels']
            assert row['active'] == (301<=row['t']<=900)
            if not row['active']:
                assert row['base']==row['strong'] and row['panels']==0
        init=read(path/'initial.json')
        key=dict(case=case,motion=motion,family=family,block=block)
        values=timeline[301:901]
        edges=sum(v['base']['edges'] for v in values)
        for profile in ('base','strong'):
            z=[v[profile] for v in values]
            graph_rows.append(dict(**key,profile=profile,original_edges=edges,
                edge_removal_pct=sum(v['panels'] for v in values)*100/edges if profile=='strong' else 0,
                mild_disk_pct=(100*sum(v['disks'] for v in values)/edges if family=='holes' else None),
                connected_ticks=sum(a['components']==1 for a in z),
                largest_mean=np.mean([a['largest'] for a in z]),
                largest_min=min(a['largest'] for a in z),
                islands_mean=np.mean([a['islands'] for a in z]),
                size_bound_mean=np.mean([a['size_bound'] for a in z]),
                size_bound_min=min(a['size_bound'] for a in z)))
        collected={}
        for arm in ARMS:
            loaded={profile:read(path/f'{arm}_{profile}.json.gz') for profile in ('base','strong')}
            a,b=(loaded[x] for x in ('base','strong'))
            assert a['frames'][:300]==b['frames'][:300] and a['served'][:300]==b['served'][:300]
            orig,other=(loaded[x] for x in a['order'])
            known={e['task']:e for e in orig['calls']}
            for e in other['calls']:
                assert e['matched']==(e['task'] in known)
                if e['matched']:
                    ref=known[e['task']]
                    assert (e['seconds'],e['proposal'],e['stage'])==(ref['seconds'],ref['proposal'],ref['stage'])
            for profile,v in loaded.items():
                z=steps(v['frames'],400)
                all_counts=Counter(e['outcome'] for e in v['calls'])
                units.append(dict(**key,arm=arm,profile=profile,cpu=v['cpu'],order='-'.join(v['order']),
                    initial_coverage=init['covered'],initial_wall_s=init['wall_s'],
                    n_tasks=len(v['calls']),matched_tasks=sum(e['matched'] for e in v['calls']),
                    n_rebuilds=sum(e['kind']=='rebuild' for e in v['calls']),
                    n_censored=all_counts['censored'],n_cancelled=all_counts['cancelled'],
                    n_rejected=all_counts['reject_illegal'],n_solver_failed=all_counts['failed'],
                    slow_tasks=sum(e['release']-e['t']>10 for e in v['calls']),
                    maximum_delay=max((e['release']-e['t'] for e in v['calls']),default=0),
                    scheduler_input_wall_s=sum(e['wall_s'] for e in v['calls']),
                    newly_measured_solver_wall_s=sum(e['wall_s'] for e in v['calls'] if not e['matched']),
                    elapsed=v['elapsed']))
                for label,(start,end) in PHASES.items():
                    ss=v['served'][start-1:end]
                    step_values=z[max(1,start-1):end]
                    line=dict(**key,arm=arm,profile=profile,phase=label,first=start,last=end,
                        A=percent(ss,400),lowest=min(ss)*100/400,
                        p05=np.quantile(ss,.05)*100/400,last_A=ss[-1]*100/400,
                        migration=step_values[:,0].mean(),head_changes=step_values[:,1].mean())
                    signals.append(line)
                    collected[arm,profile,label]=line
        for label in PHASES:
            b,x=(collected[a,'base',label] for a in ARMS)
            a,y=(collected[a,'strong',label] for a in ARMS)
            effect.append(dict(**key,phase=label,TRrs_base=b['A'],LRc_base=x['A'],
                      TRrs_strong=a['A'],LRc_strong=y['A'],
                      method_base=b['A']-x['A'],method_strong=a['A']-y['A'],
                      shield_TRrs=a['A']-b['A'],shield_LRc=y['A']-x['A'],
                      interaction=(a['A']-b['A'])-(y['A']-x['A']),
                      migration_base=b['migration']-x['migration'],
                      migration_strong=a['migration']-y['migration']))
    table(OUT/'stress_graphs.csv',graph_rows)
    table(OUT/'stress_units.csv',units)
    table(OUT/'stress_windows.csv',signals)
    table(OUT/'stress_pairs.csv',effect)
    tests=[]
    for label in PHASES:
        for motion in ('all','M1','M2'):
            r=[x for x in effect if x['phase']==label and (motion=='all' or x['motion']==motion)]
            for field in ('method_base','method_strong','shield_TRrs','shield_LRc','interaction',
                          'migration_base','migration_strong'):
                tests.append(dict(phase=label,motion=motion,metric=field,
                                  **estimates(r,field,('motion','family'))))
    table(OUT/'stress_effects.csv',tests)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',choices=('closed','stress'))
    args=parser.parse_args()
    (closed if args.batch=='closed' else stress)()


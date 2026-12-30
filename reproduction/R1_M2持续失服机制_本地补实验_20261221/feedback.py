"""Experimental closed loop. Frozen Q64 candidate generation remains read only."""
import copy
import inspect
from math import ceil
from time import perf_counter

from p1_common import R, assert_partition, part
from install_policy import Gate, complete


class TRFeedback:
    def __init__(self,n,mode,memo):
        self.gate = Gate(n,mode)
        self.memo=memo
        self.launches = []
        self.splits = []

    def launch(self,t,kind,ident,ids,groups,heads,placeholders,singletons):
        state = [(i,groups[i],heads[i],i in placeholders,i in singletons) for i in sorted(ids)]
        self.launches.append(dict(t=t,kind=kind,task=ident,
            state=[(i,list(g),h,p,s) for i,g,h,p,s in state]))

    def stage_split(self, t, log, elapsed,cpu,groups,heads,placeholders,singletons):
        ids = [e['old_id'] for e in log]
        target, roles = [], {}
        for e in log:
            if e['trimmed']:
                g = tuple(e['trimmed'])
                target.append((g,e['trimmed_head']))
                roles[g] = 'real'
            for v in e['singles']:
                target.append(((v,),v))
                roles[(v,)] = 'placeholder' if t>=301 and self.gate.mode[0]=='1' else 'straggler'
        ident = f'g{len(self.splits)}'
        release = t + max(1,ceil(elapsed))
        self.launch(t,'split',ident,ids,groups,heads,placeholders,singletons)
        event = dict(id=ident,kind='split',t_launch=t,t_release=release,wall_s=elapsed,
                     cpu_s=cpu,outcome='censored',resolved_at=None,cancelled_at=None,
                     proposal=part(target),v_s=elapsed,free=sorted(g[0] for g,v in roles.items() if v=='placeholder'))
        self.splits.append(event)
        return dict(ids=ids,rel=release,call=event,proposal=target,roles=roles)

    def stage_async(self,job,heads):
        g = job['new_groups']
        if g is None:
            return
        proposal = part(zip(g,heads,strict=True))
        included = {v for group,h in proposal for v in group}
        pads = [(v,) for v in job['nodes'] if v not in included]
        job['proposal'] = [*proposal, *[(g,g[0]) for g in pads]]
        job['roles'] = {g:'real' for g,h in proposal} | {g:'placeholder' for g in pads}
        job['call']['proposal'] = part(job['proposal'])
        job['call']['free'] = sorted(g[0] for g in pads)

    def settle(self,chk,t,job,groups,heads,placeholders,singletons,head_due,
               single_info,singleton_log,next_id):
        call = job['call']
        call['resolved_at'] = t
        if 'proposal' not in job:
            call['outcome'] = 'failed'
            return next_id,0,0
        before = part((groups[i],heads[i]) for i in job['ids'])
        output,outcome = self.gate.resolve(chk,t,call['kind'],call['t_launch'],
                          before,part(job['proposal']),call['id'],
                          {g for g,r in job['roles'].items() if r=='placeholder'})
        chosen = dict(output)
        for d in self.gate.events[-1]['decisions']:
            for v in d['masked']:job['roles'][(v,)]='placeholder'
        call['outcome'] = outcome
        call['release_illegal_groups'] = sum(
            len(g)>1 and not chk.legal_cluster(R.MQR.bits(g)) for g,h in job['proposal'])
        group_ids = {tuple(groups[i]): i for i in job['ids']}
        for g,i in group_ids.items():
            if g in chosen:
                heads[i] = chosen[g]
                continue
            del groups[i]
            del heads[i]
            head_due.pop(i,None)
            placeholders.discard(i)
            singletons.discard(i)
            info = single_info.pop(i,None)
            if info is not None:
                singleton_log.append(dict(info,t_merged=t,call=call['id'],region_nodes=sum(map(len,group_ids))))
        for g,h in output:
            if g in group_ids:
                continue
            groups[next_id],heads[next_id] = list(g),h
            role = job['roles'][g]
            if role == 'placeholder':
                placeholders.add(next_id)
            elif role == 'straggler':
                singletons.add(next_id)
                single_info[next_id] = dict(v=g[0],t_made=t,t_back=None)
            next_id += 1
        assert sum(map(len,groups.values())) == self.gate.n
        move = R.MQR.migration([g for g,h in before],[g for g,h in output],sum(len(g) for g,h in before))
        heads_changed = R.MQR.head_change_count([g for g,h in before],[h for g,h in before],
                                               [g for g,h in output],[h for g,h in output])
        call.update(migration=move,head_changes=heads_changed)
        return next_id,move,heads_changed

    def refresh(self,check,groups,heads):
        count = 0
        for i,g in groups.items():
            new = self.gate.incumbent(check,g,heads[i])
            count += heads[i]!=new
            heads[i] = new
        return count


def instrument():
    source = inspect.getsource(R.MQR.run_q47)

    def edit(old,new,n=1):
        nonlocal source
        assert source.count(old)==n,old
        source = source.replace(old,new)

    def cut(first,end,new):
        nonlocal source
        assert source.count(first)==1 and source.count(end)==1
        a,b = source.index(first),source.index(end)
        assert a < b
        source = source[:a]+new+source[b:]

    edit('skip_cached, trig, restart):','skip_cached, trig, restart, feedback):')
    edit('    busy_until = 0','    split_pending = []\n    busy_until = 0')
    cut('        if deferred is not None:', '        # 1 settle', '''        for job in [j for j in split_pending if j['rel'] <= t]:
            next_id, dm, hc = feedback.settle(chk,t,job,groups,heads,placeholders,
                singletons,head_due,single_info,singleton_log,next_id)
            M_split += dm; hc_split += hc
            n_splits += int(job['call']['outcome'] in ('installed','partial'))
            split_pending.remove(job)
''')
    cut('        for job in due:', '        # 2 head changes', '''        for job in due:
            call = job['call']
            next_id, dm, hc = feedback.settle(chk,t,job,groups,heads,placeholders,
                singletons,head_due,single_info,singleton_log,next_id)
            outcome = call['outcome']
            failed += outcome == 'failed'
            reject_illegal += outcome == 'rejected'
            installs += outcome in ('installed','partial')
            hc_install += hc
            if call['kind'] == 'rebuild':
                M_rebuild += dm
                rb_log[-1].update(t_install=t)
            else:
                M += dm
            pending.remove(job)
''')
    cut('        n_reelect = 0\n','        hc_reelect += n_reelect',
        '        n_reelect = feedback.refresh(chk,groups,heads)\n')
    edit('        locked = {cid for job in pending for cid in job[\'ids\']}',
         '        locked = {cid for job in pending + split_pending for cid in job[\'ids\']}')
    edit('            for job in pending:\n                job[\'call\'].update(outcome=\'cancelled\', cancelled_at=t)',
         '            for job in pending + split_pending:\n                job[\'call\'].update(outcome=\'cancelled\', cancelled_at=t)')
    edit('            pending.clear(); locked.clear(); busy_until = t',
         '            pending.clear(); split_pending.clear(); locked.clear(); busy_until = t')
    edit('            rids = set(groups)\n            start =',
         '''            rids = set(groups)
            feedback.launch(t,'rebuild',f'q{len(calls)}',rids,groups,heads,placeholders,singletons)
            start =''')
    edit('                seed_r = (seed + t * 7919 + rindex) % 2147483647\n                start =',
         '''                seed_r = (seed + t * 7919 + rindex) % 2147483647
                feedback.launch(t,'local',f'q{len(calls)}',rids,groups,heads,placeholders,singletons)
                start =''')
    edit('            calls.append(call)\n            pending.append',
         "            call['id']=f'q{len(calls)}'\n            calls.append(call)\n            pending.append")
    edit('                calls.append(call)\n                if region_log',
         "                call['id']=f'q{len(calls)}'\n                calls.append(call)\n                if region_log")
    edit('            rb_log.append(dict(t_launch=t,',
         '''            feedback.stage_async(pending[-1],[int(h) for _,h in out['groups']])
            rb_log.append(dict(t_launch=t,''')
    edit('                locked.update(rids)\n                n_launch += 1',
         '''                feedback.stage_async(pending[-1],[] if gs is None else [int(nodes[h]) for h in hs])
                locked.update(rids)
                n_launch += 1''')
    cut('                log = plan_split(chk, X, cand)\n','                ids = list(groups)\n',
        '''                if cand:
                    w0 = time.perf_counter(); c0 = time.process_time()
                    log = plan_split(chk,X,cand)
                    sid = feedback.stage_split(t,log,time.perf_counter()-w0,
                                               time.process_time()-c0,groups,heads,placeholders,singletons)
                    split_pending.append(sid)
                    locked.update(sid['ids'])
''')
    edit("        locks = [cid for job in pending for cid in job['ids']]",
         "        locks = [cid for job in pending + split_pending for cid in job['ids']]")
    from matched import wrap
    from interventions import modify
    source=modify(wrap(source))
    scope = vars(R.MQR).copy()
    exec(compile(source,'<experimental TRrs feedback>', 'exec'),scope)
    return scope['run_q47'],source


TR_RUN, SOURCE = instrument()


def tr_feedback(tr,meta,c,u,g,h,limit,mode,memo):
    cfg = R.CONFIG['arms']['TRrs']
    bridge = TRFeedback(tr.N,mode,memo)
    frames = []

    def record(t,a,chk,clusters):
        frames.append(part(clusters))

    def restart(a,xy,t):
        return R.R0m.start(a,xy,*c,tr.N,f'{u}-t{t}',R.NAMESPACE,
                           dict(R.start_caps(tr.N),T=cfg['T'][str(tr.N)]))

    start=perf_counter()
    result,calls,ticks = TR_RUN(tr.adjacency,lambda t:tr.positions[t],tr.N,g,h,R.unit_seed(u),
        L=c[0],U=c[1],H=c[2],gamma=R.gamma_of(meta),clk=R.Clock('measure'),repair=cfg['repair'],
        zero_latency=False,t_first=1,t_last=limit,on_tick=record,
        rule_g=cfg['rule_g'],region_budget=cfg['region_budget'],
        life=dict(positions=tr.positions,r=tr.r,horizon=10),restart=restart,feedback=bridge,
        **R.arm_options('TRrs'))
    elapsed = perf_counter()-start
    fields = ('id','kind','t_launch','t_release','outcome','resolved_at','cancelled_at',
              'wall_s','v_s','cpu_s','proposal','free','migration','head_changes','returned_stage','seed')
    events = [{k: e.get(k) for k in fields} for e in calls+bridge.splits]
    for e in events:
        e.update(memo.notes[e['id']])
    assert len(bridge.launches)==len(events)
    return dict(frames=frames,served=[x['available_nodes'] for x in ticks],
                calls=events,installs=bridge.gate.events,launches=bridge.launches,elapsed=elapsed,
                accounting=[{key:tick[key] for key in ('t','n_x','n_damaged','n_damaged_locked','n_skip_locked',
                     'locked_uavs','rb_inflight','k','n_launched_regions','n_gated_regions','n_cancelled')} for tick in ticks])


def synchronize(obj,candidate,output):
    old_ids = {tuple(sorted(g)):i for i,(g,h) in obj.cl.items()}
    new_ids = {tuple(sorted(g)):i for i,(g,h) in candidate.cl.items()}
    chosen = {g:h for g,h in output if len(g)>1}
    fixed = {i:(set(g),chosen[g]) for g,i in old_ids.items() if g in chosen}
    reserved = set(fixed)
    for g,h in sorted(chosen.items()):
        if g in old_ids:
            continue
        proposed = new_ids[g]
        if proposed in reserved:
            proposed = max(obj.next_id,candidate.next_id,1+max(reserved,default=-1))
        fixed[proposed] = set(g),h
        reserved.add(proposed)
    obj.cl = dict(sorted(fixed.items()))
    obj.next_id = max(obj.next_id, 1+max(fixed,default=-1))


def lr_feedback(tr,meta,c,u,g,h,limit,mode,memo):
    n = tr.N
    obj = R.make_arms(dict(unit=u,N=n,L=c[0],U=c[1],H=c[2]),'LRc')
    obj.init_from(g,h,R.context(tr,1,*c))
    gate = Gate(n,mode)
    frames,served,calls,launches = [],[],[],[]
    pending = None
    begin = perf_counter()
    for t in range(1,limit+1):
        a = tr.adjacency(t)
        chk = R.Checker(a,*c)
        if pending is not None and pending[0] == t:
            _, cand, call = pending
            deployed = part(R.snapshot(obj))
            proposal = part(R.snapshot(cand))
            output,outcome = gate.resolve(chk,t,'local',call['t_launch'],
                complete(deployed,range(n)), complete(proposal,range(n)),call['id'],
                {(v,) for v in call['free']})
            synchronize(obj,cand,output)
            call.update(outcome=outcome,resolved_at=t)
            pending = None
        for i,(g,h) in obj.cl.items():
            obj.cl[i] = g,gate.incumbent(chk,g,h)
        current = part(R.snapshot(obj))
        frames.append(current)
        served.append(gate.coverage(chk,current))
        if t < limit and pending is None:
            ID = f'q{len(calls)}'
            launches.append(dict(t=t,kind='local',task=ID,
                    state=[(i,sorted(g),h,False,False) for i,(g,h) in obj.cl.items()]))
            def compute():
                candidate = copy.deepcopy(obj)
                wall,cpu = R.step_time(candidate,R.context(tr,t,*c))
                return candidate,wall,cpu
            launches[-1]['next_id']=obj.next_id
            candidate,wall,cpu = memo.solve(ID,t,('LRc',obj.next_id,launches[-1]['state']),compute)
            release = t + max(1,ceil(wall))
            free=sorted(set(range(n))-{v for group,head in R.snapshot(candidate) for v in group})
            call = dict(id=ID,kind='local',t_launch=t,t_release=release,
                        outcome='censored',resolved_at=None,cancelled_at=None,wall_s=wall,cpu_s=cpu,
                        v_s=wall,free=free,**memo.notes[ID],
                        proposal=complete(part(R.snapshot(candidate)),range(n)))
            pending = release,candidate,call
            calls.append(call)
    return dict(frames=frames,served=served,calls=calls,installs=gate.events,
                launches=launches,elapsed=perf_counter()-begin)


def validate(raw,n,limit,initial=None):
    frames = raw['frames']
    assert len(frames)==len(raw['served'])==limit
    for frame in frames:
        assert_partition(frame,n)
    calls = {e['id']:e for e in raw['calls']}
    assert len(calls)==len(raw['calls'])==len(raw['launches'])
    for launch in raw['launches']:
        t=launch['t']
        scope = part((g,h) for i,g,h,p,s in launch['state'])
        snapshot = frames[t-1]
        if any(p for i,g,h,p,s in launch['state']):
            snapshot = complete(snapshot,range(n))
        assert set(scope)<=set(snapshot),(t,launch['task'])
        e=calls[launch['task']]
        assert t==e['t_launch'] < e['t_release']
        if e['outcome']=='cancelled':
            assert t<=e['cancelled_at'] < e['t_release']
    at = {(e['resolved_at'],e['id']) for e in calls.values()
          if e['outcome'] not in ('censored','cancelled','failed')}
    assert at=={(e['t'], e['task']) for e in raw['installs']}
    if initial is not None:
        state = {g for g,h in complete(initial,range(n))}
        settlements = {}
        for e in raw['installs']:
            settlements.setdefault(e['t'],[]).append(e)
        for t,frame in enumerate(frames,1):
            for e in settlements.get(t,[]):
                released = {g for g,h in e['old']}
                assert released <= state, (t,e['task'])
                state.difference_update(released)
                state.update(g for g,h in e['output'])
            assert state == {g for g,h in complete(frame,range(n))},t


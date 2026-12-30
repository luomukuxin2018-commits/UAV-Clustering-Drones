"""Research-only controller interventions. Candidate routines and the original sources are read-only."""
from p1_common import R,inputs,read,part,hashbytes
from time import monotonic,sleep
import hashlib,math,json
def modify(src):
    def replace(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    def cut(a,b,body):
        nonlocal src
        assert src.count(a)==src.count(b)==1,(a,b)
        i=src.index(a);j=src.index(b,i)
        src=src[:i]+body+src[j:]
    # Project each completed solver call to only the fields consumed by the simulator.
    # A restart receives graph/time/geometry and a trajectory-specific seed, not a current roster.
    cut('            out,new_groups,v,wall,cpu,rec = feedback.memo.solve(', '            pending.append(dict(rel=rel, ids=sorted(rids), nodes=list(range(n))',
'''            ident=f'q{len(calls)}'
            data=feedback.memo.obtain(ident,t,('rebuild',),query)
            new_groups,headlist=data['groups'],data['heads']
            v=data['v_s']
            covered_r={v for g in new_groups for v in g}
            delay=1 if t>=301 and feedback.gate.mode[1]=='1' else max(1,math.ceil(data['v_s']))
            rel=t+delay;busy_until=rel
            call=feedback.memo.task(data,ident,t,rel,'rebuild',None)
            call['n_placeholders']=len(rids & placeholders)
            calls.append(call)
''')
    replace("feedback.stage_async(pending[-1],[int(h) for _,h in out['groups']])","feedback.stage_async(pending[-1],headlist)")
    replace('                if cand:\n                    def split_work():','                if cand and not (t>=301 and feedback.gate.mode=="N00"):\n                    def split_work():')
    cut('                gs,hs,new_groups,stage,v,wall,cpu,rec,lrec,stage_times,trial_log,last_b3,last_grow,extra,packed_life = feedback.memo.solve(',
        '                pending.append(dict(rel=rel, ids=sorted(rids), nodes=nodes,',
'''                ident=f'q{len(calls)}'
                params=("local",seed_r,tuple(nodes),tuple(map(tuple,groups_local)),prior is not None,feedback.launches[-1]["state"])
                data=feedback.memo.obtain(ident,t,params,query)
                if prior is None:
                    ell=LL.lifetimes(life['positions'],t,life['r'],a,life['horizon'])
                new_groups,headlist=data['groups'],data['heads']
                delay=max(1,math.ceil(data['v_s']))
                rel=max(t,busy_until)+delay;busy_until=rel
                call=feedback.memo.task(data,ident,t,rel,'local',seed_r)
                call['n_placeholders']=len(rids & placeholders)
                calls.append(call)
''')
    replace("feedback.stage_async(pending[-1],[] if gs is None else [int(nodes[h]) for h in hs])","feedback.stage_async(pending[-1],headlist)")
    # Reuse the matrix computed by a newly executed kernel, re-create on archive hits.
    replace('                if prior is None:\n                    ell=LL.lifetimes', '                if prior is None and feedback.memo.life is not None:\n                    ell=unpack(feedback.memo.life,n)\n                elif prior is None:\n                    ell=LL.lifetimes')
    return src

def label(x):return hashlib.sha256(repr(x).encode('utf8')).hexdigest()
class Kernel:
    def __init__(self,case,arm,graphs,hist,owners,answers):
        self.case,self.arm,self.graphs=case,arm,graphs
        self.owners,self.answers=owners,answers
        self.notes={}
        self.book={};self.life=None
        self.cold=0
        for c in hist['calls']:
            key=label((case,c['t_launch'],graphs[c['t_launch']],'restart')) if c['kind']=='rebuild' else c['key']
            assert key not in self.book
            self.book[key]=c
    def obtain(self,ident,t,params,work):
        self.life=None
        kind=params[0];token=label((self.case,t,self.graphs[t],'restart')) if kind=='rebuild' else label((t,self.graphs[t],params))
        if token in self.book:
            c=self.book[token];assert t==c['t_launch'] and kind==c['kind']
            if kind=='local':assert params[1]==c['seed']
            real=None if c['proposal'] is None else [(g,h) for g,h in c['proposal'] if len(g)>1]
            res=dict(groups=None if real is None else [g for g,h in real],
                     heads=[] if real is None else [h for g,h in real],
                     **{k:c[k] for k in ['wall_s','cpu_s','v_s','returned_stage']})
            src='frozen';source_task=c['id']
        else:
            assert self.arm!='000' and t>=301,(self.case,self.arm,t,ident,kind)
            owner=(self.arm,ident)
            src,source_task=self.owners.setdefault((self.case,token),owner)
            if (src,source_task)==owner:
                x=work()
                if kind=='rebuild':
                    out,gs,v,w,cpu,_=x;stage='restart'
                    heads=[int(h) for _,h in out['groups']]
                else:
                    _,hs,gs,stage,v,w,cpu=x[:7]
                    self.life=x[-1]
                    heads=[] if gs is None else [int(params[2][h]) for h in hs]
                res=dict(groups=gs,heads=heads,wall_s=w,cpu_s=cpu,v_s=v,returned_stage=stage)
                self.answers[self.case,token]=res
                self.cold+=1
            else:
                start=monotonic()
                while (self.case,token) not in self.answers:
                    assert monotonic()-start<600,(self.case,t,src)
                    sleep(.05)
                res=self.answers[self.case,token]
        self.notes[ident]=dict(key=token,source=src,source_task=source_task,matched=src!=self.arm)
        return res
    def solve(self,ident,t,params,work):
        assert params[0]=='split'
        token=label((t,self.graphs[t],params))
        log,w,cpu=work()
        if token in self.book:
            c=self.book[token];assert c['kind']=='split' and c['t_launch']==t
            src,source_task='frozen',c['id'];w,cpu=c['wall_s'],c['cpu_s']
        else:
            assert self.arm!='000' and t>=301
            # Splits are computed in full on every visit. Their measured delay
            # must always be exactly one step even when the CPU time varies.
            src,source_task=self.arm,ident
        assert 0<=w<=1
        self.notes[ident]=dict(key=token,source=src,source_task=source_task,matched=src!=self.arm)
        return log,w,cpu
    @staticmethod
    def task(data,ident,t,rel,kind,seed):
        return dict(id=ident,kind=kind,t_launch=t,t_release=rel,seed=seed,proposal_returned=data['groups'] is not None,
                    outcome='censored',resolved_at=None,cancelled_at=None,migration=None,head_changes=None,
                    **{k:data[k] for k in ['v_s','wall_s','cpu_s','returned_stage']})

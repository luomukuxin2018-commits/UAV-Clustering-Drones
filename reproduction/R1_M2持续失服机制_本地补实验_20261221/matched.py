"""The cache lasts for one trajectory and one method only. Group state, geometry,
kernel seed and graph must agree. No decision, queue, trigger or lock is replayed."""
import hashlib, textwrap, zlib
from p1_common import np

class Matcher:
    def __init__(self,horizon):
        self.stop=horizon
        self.records={}
    def begin(self,label,graphs):
        self.label=label
        self.graphs=graphs
        self.notes={}
    def solve(self,tid,t,inputs,work):
        data=(t,self.graphs[t],inputs)
        token=hashlib.sha256(repr(data).encode('utf8')).hexdigest()
        if token in self.records:
            orig,src,res=self.records[token]
            assert data==orig
        else:
            src=self.label
            res=work()
            if t<=self.stop:self.records[token]=(data,src,res)
        self.notes[tid]=dict(key=token,source=src,matched=src!=self.label)
        return res

def wrap(source):
    def edit(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    # Record the measured solver interval, including graph construction on the first
    # local query of a tick. Only the returned values, never the solver, are shared.
    def capture(indent,finish,fields,key,pre='',post=''):
        nonlocal source
        pad=' '*indent
        marker=pad+'feedback.launch(t,'
        a=source.index('\n',source.index('\n'+marker)+1)+1
        b=source.index('\n',source.index(pad+finish,a))+1
        body=textwrap.dedent(source[a:b])
        assert body.startswith('start = time.perf_counter()')
        block='def query():\n'+textwrap.indent(pre+body+post+'return '+','.join(fields)+'\n','    ')
        block+=','.join(fields)+' = feedback.memo.solve(f"q{len(calls)}",t,'+key+',query)\n'
        source=source[:a]+textwrap.indent(block,pad)+source[b:]
    edit('            rec = clk.record()\n            call =','            call =')
    edit('                rec = clk.record()\n                call =','                call =')
    capture(12,'new_groups = [sorted(int(x)',('out','new_groups','v','wall','cpu','rec'),
            '("rebuild",feedback.launches[-1]["state"])',post='rec=clk.record()\n')
    stats=['life_calls_cut','life_fallbacks','life_fallback_proposals','life_fallback_skipped']
    edit("queue_wait=rel - delay - t, stage_v_s=dict(maintainer.last_stage_v_s),","queue_wait=rel - delay - t, stage_v_s=stage_times,")
    edit("trials=list(maintainer.last_trials or []), milp_v=","trials=trial_log, milp_v=")
    edit("b3=getattr(maintainer, 'last_b3', None),","b3=last_b3,")
    edit("grow=getattr(maintainer, 'last_grow', None),","grow=last_grow,")
    edit("stage_v=dict(maintainer.last_stage_v_s)))","stage_v=stage_times))")
    capture(16,'new_groups = [sorted(nodes[i]',('gs','hs','new_groups','stage','v','wall','cpu','rec','lrec','stage_times','trial_log','last_b3','last_grow','extra','packed_life'),
        '("local",seed_r,tuple(nodes),tuple(map(tuple,groups_local)),prior is not None,feedback.launches[-1]["state"])',
        'ell=prior\n' + '='.join(stats)+'=0\n',
        "rec=clk.record()\nstage_times=dict(maintainer.last_stage_v_s)\ntrial_log=list(maintainer.last_trials or [])\nlast_b3=getattr(maintainer,'last_b3',None)\nlast_grow=getattr(maintainer,'last_grow',None)\nextra=("+','.join(stats)+")\npacked_life=pack(ell) if prior is None else None\n")
    edit('                def query():\n                    ell=prior','                prior=ell\n                def query():\n                    ell=prior')
    edit('                delay = max(1, math.ceil(w_scale * v))',
         '                if prior is None: ell=unpack(packed_life,n)\n'+''.join(f'                {k}+=extra[{i}]\n' for i,k in enumerate(stats))+
         '                delay = max(1, math.ceil(w_scale * v))')
    edit('''                    w0 = time.perf_counter(); c0 = time.process_time()
                    log = plan_split(chk,X,cand)
                    sid = feedback.stage_split(t,log,time.perf_counter()-w0,
                                               time.process_time()-c0,groups,heads,placeholders,singletons)''',
         '''                    def split_work():
                        w0 = time.perf_counter(); c0 = time.process_time()
                        log = plan_split(chk,X,cand)
                        return log,time.perf_counter()-w0,time.process_time()-c0
                    state=[(i,list(groups[i]),heads[i],i in placeholders,i in singletons) for i in cand]
                    log,ws,cs=feedback.memo.solve(f'g{len(feedback.splits)}',t,('split',state),split_work)
                    sid = feedback.stage_split(t,log,ws,cs,groups,heads,placeholders,singletons)''')
    edit('    split_pending = []','    from matched import pack,unpack\n    split_pending = []')
    return source

def pack(ell):
    assert ell.dtype==np.int16
    return zlib.compress(ell.tobytes(),1)
def unpack(data,n):
    return np.frombuffer(zlib.decompress(data),dtype=np.int16).reshape(n,n)

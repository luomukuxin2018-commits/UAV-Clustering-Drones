"""Recompute outcomes from each sealed pair. The experiment controller is not imported."""
import sys,os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np, hashlib, gzip, json, math, csv, itertools
from collections import Counter,defaultdict
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent
Z=D.parent/'R1_闭环与400架压力_本地补实验_20261221'
Q=D.parent/'代码文件/实验项目/BHCM_v10_实验/Q64_新测试批_补充对比/server_pull/all'
def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
    return json.loads(path.read_bytes())
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(name,rows):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,obj):
    (D/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda v:v.item(),allow_nan=False),encoding='utf8')
def labels(frame):
    out={tuple(g):h for g,h in frame}
    assert len(out)==len(frame) and all(tuple(sorted(g))==g and h in g for g,h in out.items())
    return out
def members(frame):return {i for g in frame for i in g}
def pad(frame,n):
    a=members(frame)
    assert sum(map(len,frame))==len(a) and a<=set(range(n))
    return {**frame,**{(i,):i for i in range(n) if i not in a}}
def migration(a,b):
    if a==b:return (0,0,0,0)
    old={v:i for i,g in enumerate(a) for v in g}
    new={v:j for j,g in enumerate(b) for v in g}
    both=old.keys()&new.keys()
    overlaps=np.zeros((len(a),len(b)),int)
    for v in both:overlaps[old[v],new[v]]+=1
    x,y=linear_sum_assignment(overlaps,maximize=True)
    common=int(sum(overlaps[x,y]));heads_a,heads_b=list(a.values()),list(b.values())
    return (len(old)+len(new)-len(both)-common,len(new)-len(both),len(old)-len(both),
            sum(int(overlaps[i,j]>0 and heads_a[i]!=heads_b[j]) for i,j in zip(x,y)))
def blocked(xy,bounds,i,j):
    a=xy[i]/bounds;b=xy[j]/bounds;mask=np.zeros(len(i),bool)
    for d,walls in enumerate([[.23,.42,.61,.8],[.27,.51,.75]]):
        for w in walls:
            take=np.flatnonzero((a[:,d]<w)!=(b[:,d]<w))
            q=a[take];z=b[take]
            at=(w-q[:,d])/(z[:,d]-q[:,d]);along=q[:,1-d]*(1-at)+z[:,1-d]*at
            mask[take]|=(along<.2)|((along>.3)&(along<.6))|(along>.7)
    return mask
class Graph:
    def __init__(self,e):
        self.lo,self.hi,self.h=e['constraint'];self.n=e['N'];self.cache={};self.nbits=[1<<i for i in range(self.n)]
        u=e['unit']
        if e['batch']=='short':
            tr=Q/'traces/test'/(u.rsplit('-L',1)[0]+'.npz')
            start=Q/'raw/srv_test'/u/'start_GL/partition.json'
        else:
            tr=Z/'stress_raw'/u/'input.npz';start=tr.with_name('initial.json')
        assert digest(tr)==e['trace_sha256'] and digest(start)==e['start_sha256']
        j=read(start);self.init=labels([(sorted(g),h) for g,h in zip(j['groups'],j['heads'],strict=True)])
        with np.load(tr) as z:
            self.xy=z['positions'];self.radius=float(z['radius'])
            self.bad=z['bad_bits'];self.region=z['region'] if e['batch']=='long' else None
        self.hashes=read(D/'raw'/e['batch']/u/'topology.json.gz')
    def set_tick(self,t,profile):
        dist=pdist(self.xy[t])
        base=squareform((dist<=self.radius)&~np.unpackbits(self.bad[t],count=len(dist)).astype(bool))
        if profile=='strong' and 301<=t<=900:
            i,j=np.where(np.triu(base,1));cut=blocked(self.xy[t],self.region,i,j)
            base[i[cut],j[cut]]=base[j[cut],i[cut]]=False
        assert hashlib.sha256(np.packbits(base)).hexdigest()==self.hashes[profile][t]
        self.nb=[int.from_bytes(b,'little') for b in np.packbits(base,axis=1,bitorder='little')]
        self.now={}
        self.adj=base
    def heads(self,g):
        if g in self.now:return self.now[g]
        if not self.lo<=len(g)<=self.hi:return None,set()
        bits=self.nbits;mask=sum(bits[i] for i in g)
        current=tuple(self.nb[i]&mask for i in g)
        if g not in self.cache or self.cache[g][0]!=current:
            values=[]
            for v in g:
                reachable=front=bits[v];cost=0
                for h in range(1,self.h+1):
                    nxt=0
                    while front:
                        bit=front&-front;front^=bit;nxt|=self.nb[bit.bit_length()-1]
                    front=(nxt&mask)&~reachable;cost+=h*front.bit_count();reachable|=front
                    if reachable==mask or not front:break
                if reachable==mask:values.append((cost,v))
            self.cache[g]=(current,(min(values)[1] if values else None,{v for _,v in values}))
        self.now[g]=self.cache[g][1]
        return self.now[g]
    def tally(self,frm):
        miss=bad_size=bad_hop=bad_head=0
        for g,h in frm.items():
            if not self.lo<=len(g)<=self.hi:bad_size+=len(g)
            elif self.heads(g)[0] is None:bad_hop+=len(g)
            elif h not in self.heads(g)[1]:bad_head+=len(g)
        miss=self.n-sum(map(len,frm))
        return self.n-miss-bad_size-bad_hop-bad_head,bad_size,bad_hop,bad_head,miss
    def refresh(self,frame):
        return {g:(h if h in self.heads(g)[1] or self.heads(g)[0] is None else self.heads(g)[0]) for g,h in frame.items()}
def scopes(old,new):
    a=old.keys()-new.keys();b=new.keys()-old.keys()
    left={v:g for g in a for v in g};right={v:g for g in b for v in g}
    assert left.keys()==right.keys()
    todo=set(left);out=[]
    while todo:
        first=min(todo);queue=[first];todo.remove(first)
        for v in queue:
            for u in (*left[v],*right[v]):
                if u in todo:queue.append(u);todo.remove(u)
        out.append((first,{left[i]:old[left[i]] for i in queue},{right[i]:new[right[i]] for i in queue}))
    return out
def apply(graph,call,scope,e,mode,counts):
    assert scope==labels(e['old'])
    candidate=labels(call['proposal'])
    assert candidate==labels(e['candidate']) and members(candidate)==members(scope)
    assert call['free']==e['free']
    free={(v,) for v in e['free']}
    assert free<=candidate.keys()
    old=graph.refresh(scope);new={}
    for g,h in candidate.items():
        best=graph.heads(g)[0]
        new[g]=old[g] if g in old else (h if best is None else best)
    assert old==labels(e['scored_old']) and new==labels(e['scored_new'])
    out=old.copy();accepted=0
    pieces=scopes(old,new)
    for (leader,a,b),row in zip(pieces,e['decisions'],strict=True):
        assert row['leader']==leader and labels(row['old'])==a and labels(row['candidate'])==b
        s0,s1=graph.tally(a)[0],graph.tally(b)[0]
        assert row['score_old']==s0 and row['score_new']==s1
        invalid={g:('size' if not graph.lo<=len(g)<=graph.hi else 'head') for g,h in b.items() if g not in free and h not in graph.heads(g)[1]}
        assert invalid=={tuple(g):reason for g,reason in row['invalid']}
        keep=s1>=s0 and (not invalid or mode=='net')
        assert keep==row['accepted']
        counts['decisions']+=1;counts['has_invalid']+=int(bool(invalid))
        counts['bad_size']+=sum(k=='size' for k in invalid.values())
        counts['bad_head']+=sum(k=='head' for k in invalid.values())
        counts['illegal_despite_net']+=int(bool(invalid) and s1>=s0)
        counts['legal_but_loses']+=int(not invalid and s1<s0)
        counts['rejected']+=int(not keep)
        if keep:
            accepted+=1;counts['accepted']+=1;counts['ties']+=int(s0==s1)
            counts['accepted_bad']+=int(bool(invalid));counts['bad_clusters']+=len(invalid)
            counts['real_added']+=len(b.keys()-free)
            counts['released']+=len(b.keys()&free)
            counts['bad_in_range']+=int('head' in invalid.values())
            for g in a:del out[g]
            out.update(b)
    label='noop' if not pieces else 'rejected' if accepted==0 else 'installed' if accepted==len(pieces) else 'partial'
    assert label==call['outcome']==e['outcome'] and out==labels(e['output'])
    return out

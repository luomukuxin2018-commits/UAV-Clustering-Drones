"""Recreate only the initial point flagged by stress testing. No tuning or replacement.
A disjoint collection of legal clusters is a partial coverage witness, not a new evaluation arm."""
from local import *
psutil.Process().cpu_affinity([0])
r=next(r for r in manifest['rows'] if r['id']=='test-q64-m2-n400-gauss_clusters-d8-i001')
tr=trace(r);c=cons[1];L,U,H=c;u=uid(r,c);n=tr.N
a=tr.adjacency(1);xy=tr.positions[1]
stored=load(ROOT/'hard'/r['id']/'initial.json')
chk=R.Checker(a,*c)
parts,drop=R.R0m.blocks(a,L,U);present=set(sum(stored[0],[]))
def witness(part):
    free=set(part);out=[]
    while free:
        options=[]
        for h in sorted(free):
            seen={h};order=[h]
            for i in range(H):
                new=sorted({int(v) for j in seen for v in np.flatnonzero(a[j]) if v in free}-seen)
                order.extend(new);seen.update(new)
            if len(order)>=L:options.append((len(order),h,order[:U]))
        if not options:break
        _,h,group=min(options)
        assert set(group)<=free and chk.head_ok(group,h)
        out.append([sorted(group),h]);free-=set(group)
    return out
cert=[c0 for part in parts for c0 in witness(part)]
assert len({v for g,h in cert for v in g})==sum(len(g) for g,h in cert)
dump(ROOT/'hard_witness.json',dict(tick=1,unit=u,covered_by_start=len(present),components=[(len(p),len(present&set(p))) for p in parts],unusable=[(len(p),why) for p,why in drop],witness_count=sum(len(g) for g,h in cert),certificate=cert))
ell=R.LL.lifetimes(tr.positions,1,tr.r,a,10)
g,h,s,_=R.LL.start_life(a,xy,ell,*c,n,u,R.NAMESPACE,R.start_caps(n),10)
eq=sorted((tuple(sorted(m)),v) for m,v in zip(g,h))==sorted((tuple(sorted(m)),v) for m,v in zip(*stored[:2]))
dump(ROOT/'hard_start_detail.json',dict(same=eq,count=sum(map(len,g)),status=s['block_status'],blocks=[{k:b.get(k) for k in ('size','k','status','start_cpu_s','start_final','first','fallbacks')} for b in s['start'].get('per_block',[])],redo=s['redo'],dropped=s['start'].get('unserved_blocks')))

"""Independent validation of the hard-case witness using position and loss bits,
without the controller's checker or the trace adjacency method."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent
name='test-q64-m2-n400-gauss_clusters-d8-i001'
q=root.parent/'代码文件/实验项目/BHCM_v10_实验/Q64_新测试批_补充对比'
with np.load(q/'server_pull/all/traces/test'/(name+'.npz'),allow_pickle=False) as z:
    pos=z['positions'][1];bad=np.unpackbits(z['bad_bits'][1],count=79800)
    r=float(z['radius'])
assert pos.shape==(400,2)
i,j=np.triu_indices(len(pos),1)
ok=(np.linalg.norm(pos[i]-pos[j],axis=1)<=r)&(bad==0)
graph=np.zeros((400,400),bool)
graph[i[ok],j[ok]]=True
graph=graph|graph.T
left=set(range(400));comps=[]
while left:
    found={min(left)}
    while True:
        new={int(t) for t in np.where(graph[list(found)].any(0))[0]}-found
        if not new:break
        found|=new
    left-=found;comps.append(found)
def verify(parts):
    seen=set();hops=[]
    for vs,h in parts:
        assert 8<=len(set(vs))==len(vs)<=12 and h in vs and not seen.intersection(vs)
        seen.update(vs);target=set(vs);reach={h}
        for step in range(1,4):
            reach|={v for v in target if any(graph[u,v] for u in reach)}
            if reach==target:break
        assert reach==target;hops.append(step)
    return {'N':len(seen),'largest_component_coverage':len(max(comps,key=len)&seen),'clusters':len(hops),'max_hops':max(hops)}
w=json.loads((root/'hard_witness.json').read_bytes())
s=json.loads((root/'hard'/name/'initial.json').read_bytes())
assert w['unit']==name+'-L8U12H3'
report=dict(components=sorted(map(len,comps),reverse=True),original=verify(zip(s[0],s[1])),witness=verify(w['certificate']))
extended=list(zip(s[0],s[1]))+[pair for pair in w['certificate'] if set(pair[0])<=max(comps,key=len)]
report['retaining_original']=verify(extended)
(root/'witness_retaining_original.json').write_text(json.dumps(extended),encoding='utf8')
(root/'witness_check.json').write_text(json.dumps(report,indent=1),encoding='utf8')
print(report)

"""Post-hoc tabulation of frozen deployments. No solver or controller is run.
Use the archived Python environment. Writes CSV only beside this file.
"""
import csv, json, gzip, hashlib, collections, os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.spatial.distance import pdist,squareform

out=Path(__file__).resolve().parent
b=out.parent
s=b/'R1_严格逐簇闭环_本地补实验_20261221'
z=b/'R1_闭环与400架压力_本地补实验_20261221'
q=b/'代码文件/实验项目/BHCM_v10_实验/Q64_新测试批_补充对比/server_pull/all/traces/test'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))
def write(name,data):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def sha(x):return hashlib.sha256(x).hexdigest()
sums={}
inputs={}
for directory in (s,z):
    for line in (directory/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest,name=line.split('  ',1)
        sums[directory/name]=digest
def load(f):
    data=f.read_bytes()
    assert sha(data)==sums[f],f
    inputs[f]=sha(data)
    return json.loads(gzip.decompress(data))
ref={}
for cohort,f in [('native',z/'stress_windows.csv'),('strict',s/'windows.csv'),('repeat',s/'diagnostics/windows.csv')]:
    assert sha(f.read_bytes())==sums[f]
    inputs[f]=sums[f]
    for r in read(f):
        if r.get('mode','strict')=='strict':
            ref[cohort,r.get('case',r.get('unit')),r['profile'],r['arm'],r['phase']]=float(r['A'])

def graph(xy,bad,radius,bounds,obstacle):
    keep=(pdist(xy)<=radius)&~np.unpackbits(bad,count=len(xy)*(len(xy)-1)//2).astype(bool)
    g=squareform(keep)
    if obstacle:
        # Same spatial rule as the archived strict audit. Verify all graph digests.
        i,j=np.where(np.triu(g,1))
        for d,walls in enumerate(((.23,.42,.61,.80),(.27,.51,.75))):
            a,b=xy[i,d]/bounds[d],xy[j,d]/bounds[d]
            c,e=xy[i,1-d]/bounds[1-d],xy[j,1-d]/bounds[1-d]
            for w in walls:
                k=np.flatnonzero((a<w)!=(b<w))
                t=(w-a[k])/(b[k]-a[k])
                v=c[k]+(e[k]-c[k])*t
                cut=k[(v<.2)|((v>.3)&(v<.6))|(v>.7)]
                g[i[cut],j[cut]]=g[j[cut],i[cut]]=False
    return g

def state(frame,g,n,limits,labels):
    lo,hi,H=limits
    ids=np.zeros(n,dtype=np.int32)
    heads=np.full(n,-1,dtype=np.int32)
    known=set()
    for members,h in frame:
        key=tuple(sorted(members))
        assert 0<=key[0] and key[-1]<n and h in key and len(set(key))==len(key) and known.isdisjoint(key)
        known.update(key)
        if not lo<=len(key)<=hi:continue
        goal=set(key)
        found=front={h}
        for _ in range(H):
            front={v for v in goal-found if any(g[u,v] for u in front)}
            found=found|front
            if found==goal:break
        if found==goal:
            ids[members]=labels.setdefault(key,len(labels)+1)
            heads[members]=h
    return ids,heads

def tabulate(ids,heads,phase,lo,hi,common):
    x,y=ids[lo-1:hi],heads[lo-1:hi]
    stats={}
    for w in [1,3,5,10]:
        a=np.lib.stride_tricks.sliding_window_view(x,w,axis=0)
        h=np.lib.stride_tricks.sliding_window_view(y,w,axis=0)
        eligible=(a.min(-1)>0)
        same=eligible&(a.max(-1)==a.min(-1))
        fixed=same&(h.max(-1)==h.min(-1))
        assert eligible.size==(hi-lo+2-w)*x.shape[1]
        for name,arr in [('C',eligible),('M',same),('F',fixed)]:
            stats[name+str(w)]=100*arr.mean()
        if w==5:
            # Decompose all five-sample starts with the very same denominator.
            stats['start5']=100*(a[:,:,0]>0).mean()
            stats['lost_compliance']=stats['start5']-stats['C5']
            stats['member_change']=stats['C5']-stats['M5']
            stats['head_change']=stats['M5']-stats['F5']
    assert abs(stats['C1']-ref[common['cohort'],common['unit'],common['profile'],common['arm'],phase])<1e-8
    assert stats['C1']==stats['M1']==stats['F1']
    return {**common,'phase':phase,**stats}

def one(folder,profile,repeat):
    u=folder.name
    short=profile=='short'
    tag='strict' if short or repeat else profile
    arms=['TRrs','LRc']
    data={('repeat' if repeat else 'strict',arm):load(folder/f'{arm}_{tag}.json.gz') for arm in arms}
    a=next(iter(data.values()))
    n,T=a['N'],len(a['frames'])
    assert a['profile']==profile and T==(300 if short else 1200)
    tr=q/(u.rsplit('-L',1)[0]+'.npz') if short else z/'stress_raw'/u/'input.npz'
    inputs[tr]=sha(tr.read_bytes())
    assert inputs[tr]==a['input_trace_sha256']
    with np.load(tr) as ar:
        pos,bad,radius=ar['positions'],ar['bad_bits'],float(ar['radius'])
        bounds=ar['region'] if not short else None
    hashes=load(folder/'topology.json.gz')[profile]
    if not (short or repeat):
        for arm in arms:
            data['native',arm]=load(z/'stress_raw'/u/f'{arm}_{profile}.json.gz')
    for (cohort,arm),r in data.items():
        assert len(r['served'])==len(r['frames'])==T
        if cohort!='native':
            assert r['mode']=='strict' and r['input_trace_sha256']==inputs[tr] and r['constraint']==a['constraint']
    states={k:[] for k in data}
    labels={}
    for t in range(1,T+1):
        g=graph(pos[t],bad[t],radius,bounds,profile=='strong' and 301<=t<=900)
        assert sha(np.packbits(g))==hashes[t],(u,t)
        for k,r in data.items():
            ids,heads=state(r['frames'][t-1],g,n,a['constraint'],labels)
            assert np.count_nonzero(ids)==r['served'][t-1],(u,k,t)
            states[k].append((ids,heads))
    results=[]
    for (cohort,arm),stack in states.items():
        x,y=np.stack(stack,axis=1)
        info=dict(cohort=cohort,unit=u,profile=profile,motion=a['motion'],N=n,arm=arm)
        for phase,lo,hi in ([('all',1,T)] if short else [('all',1,T),('on',301,900),('post',901,1200)]):
            results.append(tabulate(x,y,phase,lo,hi,info))
    return results,len(data)*T,T

def main():
    assert __debug__
    windows=[]
    nframes=ngraphs=0
    for root,profiles in [(s/'raw/short',['short']),(s/'raw/long',['base','strong']),(s/'diagnostics/raw/long',['strong'])]:
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            for profile in profiles:
                rows,nf,ng=one(folder,profile,'diagnostics' in folder.parts)
                windows+=rows
                nframes+=nf
                ngraphs+=ng
        print(root,len(windows),nframes,flush=True)
    assert nframes==165600 and ngraphs==54000
    groups=collections.defaultdict(dict)
    for r in windows:
        for size in (['all',r['N']] if r['profile']=='short' else [r['N']]):
            key=(r['cohort'],r['profile'],r['motion'],size,r['phase'])
            groups[key].setdefault(r['unit'],{})[r['arm']]=r
    totals=[]
    for key,byunit in groups.items():
        n=len(byunit)
        assert n==((30 if key[3]=='all' else 10) if key[1]=='short' else 6)
        for k in list(windows[0])[7:]:
            x=np.array([[v[arm][k] for arm in ['TRrs','LRc']] for v in byunit.values()])
            d=x[:,0]-x[:,1]
            totals.append(dict(zip(['cohort','profile','motion','N','phase'],key),metric=k,n=n,
                         TRrs=x[:,0].mean(),LRc=x[:,1].mean(),delta_pp=d.mean(),
                         higher=(d>1.e-9).sum(),equal=(abs(d)<=1.e-9).sum(),lower=(d< -1.e-9).sum()))
    write('window_units.csv',windows)
    write('window_summary.csv',totals)
    write('window_sources.csv',[{'path':f.relative_to(b).as_posix(),'sha256':inputs[f]} for f in sorted(inputs)])
    print('rows, frames, graphs, inputs:',len(windows),nframes,ngraphs,len(inputs))

if __name__=='__main__':main()

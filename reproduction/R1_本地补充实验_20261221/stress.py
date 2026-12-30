from local import *
class Blocked:
    def __init__(self,tr):
        self.tr=tr;self.N=tr.N;self.positions=tr.positions;self.r=tr.r
        self.holes=tr.arrays['holes'];self.rho=float(tr.arrays['hole_radius'])
        self.counts={}
    def adjacency(self,t):
        a=self.tr.adjacency(t);i,j=np.where(np.triu(a,1));p=self.positions[t,i];d=self.positions[t,j]-p
        q=(d*d).sum(1)
        mask=np.zeros(len(i),bool)
        for ctr in self.holes:
            tt=(((ctr-p)*d).sum(1)/np.maximum(q,1e-20)).clip(0,1)
            mask|=((p+d*tt[:,None]-ctr)**2).sum(1)<=self.rho**2
        self.counts[t]=(int(mask.sum()),len(i));a[i[mask],j[mask]]=False;a[j[mask],i[mask]]=False
        return a
def smooth(tr,k):
    rng=np.random.default_rng(62477+k)
    xy=tr.positions[0];bounds=tr.arrays['region']
    radius=np.minimum(70.,np.minimum(xy,bounds-xy).min(1)*.49)
    angles=rng.uniform(0,2*np.pi,tr.N)+np.arange(301)[:,None]*.07*rng.choice([-1,1],tr.N)
    q=np.stack([np.sin(angles),np.cos(angles)],axis=2)*radius[None,:,None]
    tr.positions=xy+(q-q[0]);p=tr.positions
    assert (p>=0).all() and (p<=bounds).all()
    v=np.diff(p,axis=0)
    return dict(v_max=np.linalg.norm(v,axis=2).max(),a_max=np.linalg.norm(np.diff(v,axis=0),axis=2).max(),omega=.07,speed_mean=np.linalg.norm(v,axis=2).mean())
def one(k,cpu):
    psutil.Process().cpu_affinity([cpu])
    T=R.T;T.NS_SEED='drones-r1-local-20261221';T.BLOCK=k%3;T.SPLIT='r1'
    fam=['uniform_rgg','holes'][k//3]
    arr,r,a=T.make_trace('M2',100,fam,12,ticks=1201)
    p=ROOT/'stress'/r['id'];p.mkdir(exist_ok=True,parents=True)
    path=p/'input.npz';T.save_npz(path,arr,r);tr=T.Trace(path)
    assert np.array_equal(tr.adjacency(0),a)
    c=[8,12,3];u=uid(r,c);info={'trace_sha':sha(path)}
    def run(arm,case,duration,wait=0):
        f=p/(case+'_'+arm+'.json')
        if f.exists():return
        a=execute(tr,r,c,u,ini,arm,duration,wait)
        dump(f,a)
        print(k,case,arm,round(a['duration'],3),flush=True)
    ini=boot(tr,u,c);dump(p/'initial.json',ini)
    for name in (['TRrs','LRc'] if k%2==0 else ['LRc','TRrs']):
        for case in (['control','wait'] if k%2==0 else ['wait','control']):run(name,case,300,int(case=='wait'))
    for name in ['TRrs','LRc','Rp10']:run(name,'long',1200)
    if fam=='holes':tr=Blocked(tr);case='shield'
    else:
        info['motion']=smooth(tr,k);case='smooth'
        np.save(p/'smooth_positions.npy',tr.positions,allow_pickle=False)
    ini=boot(tr,u,c);dump(p/'changed_initial.json',ini)
    for name in ['TRrs','LRc','Rp10']:run(name,case,300)
    if fam=='holes':info['links']=np.sum([tr.counts[t] for t in range(1,301)],axis=0)
    dump(p/'info.json',info)
def runset(i):
    for k in [i,i+3]:
        try:one(k,[0,1,3][i])
        except Exception:(ROOT/('stress_'+str(k)+'.err')).write_text(traceback.format_exc(),encoding='utf8')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(runset,range(3)))

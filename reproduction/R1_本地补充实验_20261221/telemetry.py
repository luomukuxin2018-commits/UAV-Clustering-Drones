from local import *
# Use the frozen experiment driver's method to keep the whole closed loop, but audit the physical graph
# in a separate recorder outside the controller's measured time. The controller's own records remain intact.
def driver():
    code=inspect.getsource(execute)
    def swap(a,b):
        nonlocal code
        assert code.count(a)==1;code=code.replace(a,b)
    swap('extra=0):','extra=0,actual=None):')
    swap('    def record(t,a,chk,clusters):rec.add(t,chk,clusters,n,n)',"""    truth=R.X.Recorder(n,*c,limit+1)
    def record(t,a,chk,clusters):
        rec.add(t,chk,clusters,n,n)
        truth.add(t,R.Checker(actual.adjacency(t),*c),clusters,n,n)""")
    swap('    duration=clock()-t0','    stats["visible_A"]=100*rec.served[1:].mean()\n    rec=truth\n    duration=clock()-t0')
    g=globals().copy();exec(compile(code,'<perception>','exec'),g)
    return g['execute']
simulate=driver()
class Perception:
    def __init__(self,tr,ids):
        self.N=tr.N;self.r=tr.r;self.positions=tr.positions[ids];self.ids=ids;self.tr=tr
    def adjacency(self,t):return self.tr.adjacency(self.ids[t])
def one(k):
    psutil.Process().cpu_affinity([3 if k%2==0 else 13])
    p=sorted((ROOT/'stress').iterdir())[k];tr=R.T.Trace(p/'input.npz');r=tr.meta
    c=(8,12,3);u=uid(r,c);init=load(p/'initial.json');assert r['id']==p.name
    lag=np.maximum(1,np.arange(301)-1);lag[0]=0
    loss=lag.copy();rng=np.random.default_rng(20261222+k)
    for t in range(3,301):
        if rng.random()<.10:loss[t]=loss[t-1]
    arms=list(itertools.product(('TRrs','LRc'),('sync','lag','lost')))
    random.Random(20261223+k).shuffle(arms)
    for arm,case in arms:
        f=ROOT/'telemetry'/p.name/(arm+'_'+case+'.json')
        if f.exists():continue
        ids=dict(sync=np.arange(301),lag=lag,lost=loss)[case]
        z=simulate(Perception(tr,ids),r,c,u,init,arm,300,actual=tr)
        z['ages']=np.arange(1,301)-ids[1:]
        if case=='sync':assert abs(z['stats']['visible_A']-z['A'])<1e-9
        dump(f,z)
        print(k,arm,case,flush=True)
def half(i):
    for k in range(i,6,2):one(k)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(half,[0,1]))

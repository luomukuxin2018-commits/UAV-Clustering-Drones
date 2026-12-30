from local import *
def worker(k):
    psutil.Process().cpu_affinity([4+k])
    for idx in sorted([i for i in range(15,30) if i%8==k],reverse=True):
        r,c=sample()[idx];u=uid(r,c);tr=trace(r);p=ROOT/'dynamic'/u
        z=load(p/'start.json');init=z['groups'],z['heads'],z['duration']
        arms=['TRrs','regionOff','none','full','cold','LRc','LRgate','O1s','O2s','O3s','Vs','Rp10']
        random.Random(20261221+idx).shuffle(arms)
        for a in reversed(arms):
            if a not in ['TRrs','regionOff']:continue
            assert load(p/(a+'.json'))['cpu']==[4+k]
            f=ROOT/'repeat'/u/(a+'.json')
            if not f.exists():dump(f,execute(tr,r,c,u,init,a))
            print(idx,a,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:list(pool.map(worker,range(8)))

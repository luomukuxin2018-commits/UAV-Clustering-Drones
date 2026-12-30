"""Q59 offline migration-cost curves from Q58 development or Q64 new test archives."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
COSTS=(0,1,2,3,5,10)
DEV_ARMS=('W1Base','W1C','Rf64','Rp5','Rp10','Rp30','Rp60')
DEV_PAIRS=[('W1Base',a) for a in DEV_ARMS[2:]]+[('W1C','Rf64')]
TEST_PAIRS=[('TR',a) for a in ('Rf64','Rp10','Rp30')]
BOOT_NS='bhcm-q59-boot-20261108'; BOOT_N=10000


def jload(p):
    p=Path(p)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def migrants(prev_cid, cid):
    # Same full-label overlap matrix, order and zero-overlap filtering as metrics.changes.
    a,b=prev_cid,cid; both=(a>=0)&(b>=0)
    changed=(a<0)&(b>=0)
    if both.any():
        na,nb_=int(a.max())+1,int(b.max())+1
        ov=np.zeros((na,nb_),np.int32); np.add.at(ov,(a[both],b[both]),1)
        r,c=linear_sum_assignment(-ov); keep=ov[r,c]>0; r,c=r[keep],c[keep]
        match=np.full(nb_,-1); match[c]=r
        changed[both]=match[b[both]]!=a[both]
    return changed


def cost_curve(served, moving):
    total=served[1:].size; values={}
    for c in COSTS:
        joining=np.zeros_like(served,dtype=bool)
        for offset in range(c):
            joining[1+offset:] |= moving[1:len(moving)-offset]
        values[str(c)]=float(np.count_nonzero(served[1:] & ~joining[1:])/total)
    return values


def read_run(d, unit, arm):
    r=jload(d/'result.json')
    assert r['unit']==unit and r['arm']==arm and r['t_last']==300
    with np.load(d/'archive.npz',allow_pickle=False) as archive:
        cid=archive['cid']; served=np.unpackbits(archive['served'],axis=1,count=r['N']).astype(bool)
    moving=np.zeros_like(cid,dtype=bool)
    rows={row['t']:row for row in jload(d/'ticks.json.gz')['rows']}
    for t in range(2,301):
        moving[t]=migrants(cid[t-1],cid[t])
        assert int(moving[t].sum())==rows[t]['moved']+rows[t]['joined']
    values=cost_curve(served,moving)
    assert abs(values['0']-r['summary']['A_node'])<=1e-12
    assert all(values[str(b)]<=values[str(a)] for a,b in zip(COSTS,COSTS[1:]))
    return dict(unit=unit,arm=arm,trace=r['trace'],N=r['N'],mobility=r['mobility'],L=r['L'],U=r['U'],H=r['H'],
                A_c=values,m=float(moving[2:].sum()/(300*r['N'])))


def inputs(part, raw):
    folder='Q58_连续队列与同批重跑_开发集' if part=='dev' else 'Q64_新测试批_补充对比'
    assert raw.name=='srv_'+part and raw.is_relative_to((ROOT/folder/'server_pull').resolve())
    plan=jload(raw/'plan.json'); assert plan['phase']==part
    arms=DEV_ARMS if part=='dev' else tuple(jload(ROOT/folder/'config.json')['arms'])
    units=sorted({t['unit'] for t in plan['tasks']})
    assert len(units)==(174 if part=='dev' else 522)
    expected={f'{u}/{a}W_r1' for u in units for a in arms}
    planned={f"{t['unit']}/{t['run']}_r{t['rep']}" for t in plan['tasks']}
    committed={p.parent.relative_to(raw).as_posix() for p in raw.glob('*/*/committed.json') if not p.parent.parent.name.startswith('_')}
    assert len(plan['tasks'])==len(expected)==(1218 if part=='dev' else 522*len(arms))
    if part=='test': assert len(expected) in (7308,7830)
    assert planned==expected==committed
    return arms,units


def statement(cell):
    if cell['lo']>0: return '高于'
    if cell['hi']<0: return '低于'
    return '分不出'


def panel(by_n, label, words=False):
    def estimate(values, name):
        seed=int.from_bytes(hashlib.sha256(json.dumps([BOOT_NS,name]).encode()).digest()[:8],'big')
        rng=np.random.default_rng(seed); draws=np.zeros(BOOT_N)
        for n in sorted(values):
            x=np.asarray(values[n]); draws+=x[rng.integers(0,len(x),(BOOT_N,len(x)))].mean(1)
        draws/=len(values)
        out=dict(D=float(np.mean([np.mean(v) for v in values.values()])),lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)))
        if words: out['statement']=statement(out)
        return out
    return dict(equal_weight=estimate(by_n,label),by_N={str(n):estimate({n:by_n[n]},label+f'-N{n}') for n in sorted(by_n)})


def trace_values(recs, arm, key, c, other):
    idx={(r['unit'],r['arm']):r for r in recs}; grouped=defaultdict(list); sizes={}
    for r in recs:
        if r['arm']!=arm: continue
        value=r['A_c'][str(c)] if key=='A_c' else r['m']
        if other is not None: value=100*(value-idx[r['unit'],other]['A_c'][str(c)])
        group=(r['mobility'],r['trace']); grouped[group].append(value); sizes[group]=r['N']
    by_mob={m:defaultdict(list) for m in ('M1','M2')}
    for group in sorted(grouped): by_mob[group[0]][sizes[group]].append(float(np.mean(grouped[group])))
    return by_mob


def crossing(points):
    negative=False
    for c in COSTS:
        value=points[str(c)]
        if negative and value>0: return c
        negative |= value<0
    return '0–10 拍内没有'


def summarize(recs, arms, pairs, part):
    levels={a:{str(c):{m:panel(xs,f'{part}-A_c-{a}-c{c}-{m}') for m,xs in trace_values(recs,a,'A_c',c,None).items()} for c in COSTS} for a in arms}
    differences={a+'-'+b:{str(c):{m:panel(xs,f'{part}-A_c-{a}-{b}-c{c}-{m}',words=True)
                                for m,xs in trace_values(recs,a,'A_c',c,b).items()} for c in COSTS} for a,b in pairs}
    statements=[dict(comparison=pair,c=int(c),mobility=m,size=size,**cell)
                for pair,curves in differences.items() for c,mobs in curves.items() for m,p in mobs.items()
                for size,cell in [('equal_weight',p['equal_weight']),*p['by_N'].items()]]
    return dict(levels=levels,differences=differences,
                crossings={pair:{m:crossing({str(c):curves[str(c)][m]['equal_weight']['D'] for c in COSTS}) for m in ('M1','M2')} for pair,curves in differences.items()},
                m={a:{m:panel(xs,f'{part}-m-{a}-{m}') for m,xs in trace_values(recs,a,'m',0,None).items()} for a in arms},
                statements=statements)


def readout(part, raw):
    raw=raw.resolve(); arms,units=inputs(part,raw)
    recs=[read_run(raw/u/f'{a}W_r1',u,a) for u in units for a in arms]
    pairs=DEV_PAIRS if part=='dev' else TEST_PAIRS
    out=summarize(recs,arms,pairs,part)
    assert len(out['statements'])==(288 if part=='dev' else 144)
    out.update(scope='开发轨迹，只作开发描述' if part=='dev' else 'Q64 新测试批，按运动和规模汇总',
               assumptions='c 为假设的入簇代价拍数，不是测量值。每项单独 95% 区间，无整体错误率控制。',
               costs=list(COSTS),counts=dict(units=len(units),runs=len(recs),arms=len(arms)),
               metric_units=dict(A_c='占比',differences='百分点 pp',m='换簇 UAV 拍数 / (300N)'),
               checks=dict(C1=True,C2=True,C3=True),sources=dict(raw=str(raw),plan_sha256=sha(raw/'plan.json'),reader_sha256=sha(__file__)))
    p=HERE/f'summary/q59_{part}.json'; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    print('Q59_SUMMARY_OK',part,'runs',len(recs),'statements',len(out['statements']))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='part',required=True)
    for part in ('dev','test'): sub.add_parser(part).add_argument('--raw',type=Path,required=True)
    a=ap.parse_args(); readout(a.part,a.raw)


if __name__=='__main__': main()

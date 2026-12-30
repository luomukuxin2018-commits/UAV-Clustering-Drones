"""Q25 verification entry adapted for Q51 task records and vendor validation."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from bhcm.vendor.validation import validate_partition
T=30.

def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def recorded(arm_rec, name):
    if name == 'B3E+':
        x = next(z for z in arm_rec['readings'] if z['t_read'] == T); return bool(x['legal']), x.get('K'), x.get('J')
    x = next(z for z in arm_rec['readings'] if z['t_read'] == T)['native']; return bool(x['legal']), x.get('K'), x.get('J')

def verify(raw,manifest):
    rows={r['id']:r for r in json.loads(Path(manifest).read_text(encoding='utf-8'))['rows']}
    passed=failed=target_misses=0
    for line in Path(raw).read_text(encoding='utf-8').splitlines():
        r=json.loads(line);row=rows[r['id']];path=Path(manifest).parent/Path(row['path']).relative_to(HERE.name)
        assert file_sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as z:a=np.asarray(z['adjacency'],bool)
        if r['kind']=='X':
            x=r['X']
            if x['partition'] is not None:
                v=validate_partition(a,x['partition'],row['L'],row['U'],row['H'],row['Kstar'])
                ok=v.valid and v.distance_sum==x['objective']
                passed+=ok;failed+=not ok
            continue
        arms=[(name,r[name],row['Kstar']) for name in ('B3E+','J2','G')] if r['kind']=='H' else [('B3E+',x['arm'],x['K']) for x in r['K_runs']]
        for name,arm,target in arms:
            saved=arm['saved30'];legal,K,J=recorded(arm,name)
            if not saved['legal']:
                ok=not legal
            else:
                part=[dict(head=h,members=m) for h,m in saved['clusters']]
                v=validate_partition(a,part,row['L'],row['U'],row['H'],saved['K'])
                ok=legal and v.valid and v.K==K==saved['K'] and v.distance_sum==J==saved['J']
                target_misses+=saved['K']!=target
            passed+=ok;failed+=not ok
    print('PARTITIONS_PASS',passed,'FAIL',failed)
    assert failed==0
    return dict(passed=passed,failed=failed,target_k_misses=target_misses)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('raw',nargs='?',type=Path,default=HERE/'raw/formal/results.jsonl')
    ap.add_argument('--manifest',type=Path,default=HERE/'inputs_manifest_test.json')
    a=ap.parse_args();result=verify(a.raw,a.manifest)
    out=HERE/'summary';out.mkdir(exist_ok=True)
    (out/'verify_partitions.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()

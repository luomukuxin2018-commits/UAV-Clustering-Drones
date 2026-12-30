from pathlib import Path
import os,sys,importlib.util,json,time,psutil,hashlib,traceback
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
psutil.Process().cpu_affinity([2])
out=Path(__file__).resolve().parent
x=out.parent/'代码文件/实验项目/BHCM_v10_实验'
def module(p):
    s=importlib.util.spec_from_file_location(p.stem,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test21():
    mod=module(next(x.glob('Q21_*/test_q21.py')))
    # Preserve all checks, direct the historical test's one output to this run's own folder.
    assert digest(Path(mod.bp.__file__)).startswith('6e05c396ed50')
    mod.HERE=out
    mod.main()
def test28():
    mod=module(next(x.glob('Q28_*/test_greedy.py')))
    assert digest(Path(mod.GR.__file__))==digest(next(x.glob('Q54_*/static/greedy_recom.py')))
    a=mod.run_all()
    assert len(a['t1'])==4
    (out/'greedy.json').write_text(json.dumps(a,indent=2),encoding='utf8')
for f in [test28,test21]:
    try:f()
    except Exception:
        (out/(f.__name__+'.err')).write_text(traceback.format_exc(),encoding='utf8')

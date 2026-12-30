"""Text copy from Q22_静态分簇改进确认/run.py. Nodes unchanged; imports relocated."""
import json
from pathlib import Path
from . import q21run as R
ROOT = Path(__file__).resolve().parents[3] / '1_环境与测试集' / '数据'   # [整理] 原为 parents[2]（实验文件夹的上一级）
import os, time


TUNED = ROOT / 'Q21_同类约束分簇对比' / 'tuned.json'


def j2_params(row):
    return R.resolve(json.loads(TUNED.read_text(encoding='utf-8'))['chosen']['J2'], row)


def preflight():
    import psutil
    me = {os.getpid(), os.getppid()}; bad = []
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if 'python' in (p.info['name'] or '').lower() and p.info['pid'] not in me: bad.append((p.info['pid'], ' '.join(p.info['cmdline'] or [])[:160]))
        except Exception:
            pass
    psutil.cpu_percent(None); time.sleep(60); load_ = psutil.cpu_percent(None) / 100 * psutil.cpu_count()
    return bad, load_

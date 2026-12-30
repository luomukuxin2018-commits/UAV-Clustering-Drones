"""Text copy from Q22_静态分簇改进确认/run.py (top-level nodes: TUNED, j2_params). Only the edits listed in EDITS.md differ."""
import json
from pathlib import Path
from . import q21run as R
ROOT = Path(__file__).resolve().parents[3] / '1_环境与测试集' / '数据'   # [整理] 原为 parents[2]（实验文件夹的上一级）


TUNED = ROOT / 'Q21_同类约束分簇对比' / 'tuned.json'


def j2_params(row):
    return R.resolve(json.loads(TUNED.read_text(encoding='utf-8'))['chosen']['J2'], row)

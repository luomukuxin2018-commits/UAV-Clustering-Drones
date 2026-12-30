"""把三类文件夹放进 sys.path，供 1_环境与测试集 里的运行程序在开头调用：layout.use('static') 或 layout.use('dynamic')。

bhcm 和静态部分的 b3ep 按类拆在三个文件夹里，都没有 __init__.py，是 Python 的命名空间包，
所以拆开以后导入名（from bhcm.vendor import maint、from b3ep import q23run 等）和原来一样。
动态部分的 b3ep 是算法 1 的计数版，整个放在 3_本文方法/动态/b3ep，和静态版不会同时导入。
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
CATEGORIES = ('1_环境与测试集', '2_对比算法', '3_本文方法')
DATA = REPO / '1_环境与测试集' / '数据'
PARTS = {'static': '静态', 'dynamic': '动态'}
_used = []


def roots(part):
    sub = PARTS[part]
    return [REPO / c / sub for c in CATEGORIES] + [REPO / c for c in CATEGORIES]


def use(part):
    for p in reversed(roots(part)):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if part not in _used:
        _used.append(part)


def find(rel, *first, strict=True):
    """在给定目录和已启用的各类文件夹里找相对路径 rel 的文件（用于记录代码的 SHA-256）。"""
    for base in list(first) + [r for part in (_used or list(PARTS)) for r in roots(part)]:
        p = Path(base) / rel
        if p.is_file():
            return p
    if strict:
        raise FileNotFoundError(rel)
    return None

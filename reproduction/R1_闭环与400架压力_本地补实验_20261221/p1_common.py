"""Read-only Q64 inputs and experiment archive helpers."""
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
PAPER = OUT.parent
OLD = PAPER / 'R1_本地补充实验_20261221'
P0 = PAPER / 'R1_P0_本地补实验_20261221'
sys.path[:0] = [str(P0), str(OLD)]
import base as inputs

R, np, psutil = inputs.R, inputs.np, inputs.psutil
LIMIT = 1200
STRESS_CONSTRAINT = (8, 12, 3)
NAMESPACE = 'drones-r1-feedback-400-stress-20261221-r1'
CORES = tuple(range(10))


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'), default=lambda v: v.tolist())
    stage = path.with_suffix(path.suffix + '.tmp')
    stage.write_bytes(gzip.compress(data.encode(), compresslevel=3, mtime=0)
                      if path.suffix == '.gz' else (data + '\n').encode())
    os.replace(stage, path)


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hashbytes(array):
    return hashlib.sha256(array).hexdigest()


def part(clusters):
    return tuple(sorted((tuple(sorted(map(int, g))), int(h)) for g, h in clusters))


def assert_partition(frame, n):
    flat = [v for g, h in frame for v in g]
    assert len(flat) == len(set(flat))
    assert all(0 <= v < n for v in flat)
    assert all(h in g for g, h in frame)


def constraints(s):
    return tuple(map(int, s))


def protected():
    for directory in (PAPER / '期刊论文', inputs.X / 'bhcm', inputs.Q):
        for path in directory.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or 'server_pull' in path.parts:
                continue
            if directory == PAPER / '期刊论文' or path.suffix in ('.py', '.json'):
                yield path
    for old in (P0, OLD):
        yield old / 'SHA256SUMS.txt'

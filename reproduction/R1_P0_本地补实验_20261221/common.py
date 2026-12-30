"""Read-only inputs and output paths for the P0 supplement."""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'R1_本地补充实验_20261221'
sys.path.insert(0, str(OLD))
import base as inputs

R, np, psutil = inputs.R, inputs.np, inputs.psutil
ARMS = ('TRrs', 'LRc', 'O1s', 'O2s', 'O3s', 'Vs')
LIMIT = 300


def cases():
    for block in (0, 1):
        for r, c in inputs.sample():
            if block:
                r, = [x for x in inputs.rows if x['block'] == block and all(
                    x[k] == r[k] for k in ('mobility', 'N', 'family', 'target_degree'))]
            yield r, c


def initial(r, c):
    u = inputs.uid(r, c)
    g, h, _ = inputs.start(r, c)
    return u, g, h


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    as_text = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                         separators=(',', ':'), default=lambda value: value.tolist())
    target = path.with_suffix(path.suffix + '.tmp')
    target.write_bytes(gzip.compress(as_text.encode(), compresslevel=3, mtime=0)
                       if path.suffix == '.gz' else (as_text + '\n').encode())
    os.replace(target, path)


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def canonical(clusters):
    return tuple(sorted((tuple(sorted(map(int, g))), int(h)) for g, h in clusters))

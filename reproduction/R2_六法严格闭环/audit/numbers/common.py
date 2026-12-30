import csv
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import psutil

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DRONES = ROOT.parent
PROJECT = DRONES / "代码文件" / "实验项目" / "BHCM_v10_实验"

def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def load(path):
    return json.loads(path.read_bytes())

def write(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def index(records, cols):
    result = {tuple(x[c] for c in cols): x for x in records}
    assert len(result) == len(records), ("duplicates", cols, len(result), len(records))
    return result

class Check:
    def __init__(self):
        self.counts = {}
        self.max_numeric_diff = {}
        self.errors = []

    def equal(self, key, calc, saved, tolerance=1e-10):
        column = key[0] if isinstance(key, tuple) else key
        self.counts[column] = self.counts.get(column, 0) + 1
        if isinstance(calc, bool):
            same = str(calc) == str(saved)
        elif isinstance(calc, int):
            same = str(calc) == str(saved)
        elif calc is None:
            same = saved in (None, "")
        elif isinstance(calc, float):
            same = saved not in (None, "") and abs(calc - float(saved)) <= tolerance
            if saved not in (None, ""):
                diff = abs(calc - float(saved))
                self.max_numeric_diff[column] = max(self.max_numeric_diff.get(column, 0), diff)
        else:
            same = calc == saved
        if not same:
            self.errors.append({"key": key, "expected": calc, "observed": saved})

    def tables(self, actual, snapshot, cols, exclude=()):
        a, b = index(actual, cols), index(snapshot, cols)
        assert a.keys() == b.keys(), (list(a.keys() - b.keys())[:8], list(b.keys() - a.keys())[:8])
        for key, item in a.items():
            assert set(item) == set(b[key]) | set(exclude), key
            for column, value in item.items():
                if column not in exclude:
                    self.equal((column, *key), value, b[key][column])

    def finish(self, name, extra):
        data = {"logical_cpus": psutil.Process().cpu_affinity(), "field_counts": self.counts,
                "max_numeric_diff": self.max_numeric_diff, "errors": self.errors, **extra}
        (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(self.errors)} field differences in {sum(self.counts.values())} checks", flush=True)
        assert not self.errors, self.errors[:12]

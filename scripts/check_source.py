"""Verify the archived source records and run small synthetic software checks.

Run from a checkout with: python -I -B -X utf8 scripts/check_source.py
No simulation, output files, network requests or data archives are required.
"""
from pathlib import Path
import ast
import hashlib
import json
import sys
import unittest


HERE = Path(__file__).resolve().parents[1]
REP = HERE / "reproduction"
BATCH = REP / "R2_六法严格闭环"
BH = REP / "代码文件" / "实验项目" / "BHCM_v10_实验"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    expected = json.loads((HERE / "docs" / "frozen-r2.json").read_bytes())
    if len(expected) != 24:
        raise RuntimeError("Unexpected size of R2 source manifest")
    for path, value in expected.items():
        full = REP / path
        if not full.is_file() or digest(full) != value:
            raise RuntimeError(f"Frozen source mismatch: {path}")
    print(f"R2 frozen source files: {len(expected)} of 24")
    q25 = next(BH.glob("Q25_*"))
    rows = json.loads((q25 / "inputs_manifest_smoke.json").read_bytes())["rows"]
    for row in rows:
        if digest(BH / row["path"]) != row["sha256"]:
            raise RuntimeError("A static test fixture failed its checksum")
    print(f"Static fixtures: {len(rows)}")
    sources = 0
    for folder in [REP, *[d for d in HERE.iterdir() if d.is_dir() and d.name[:2] in ("1_", "2_", "3_")]]:
        for f in folder.rglob("*.py"):
            ast.parse(f.read_text(encoding="utf-8-sig"), filename=str(f))
            sources += 1
    print(f"Parsed {sources} implementation and reproduction modules")
    sys.path.insert(0, str(BATCH))
    import test_controllers
    import test_state_sync
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_controllers.GateTest))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_state_sync))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    for mod in ("q64run", "run_experiment", "p1_common", "base", "run", "state_sync", "feedback"):
        source = Path(sys.modules[mod].__file__).resolve()
        if not source.is_relative_to(REP):
            raise RuntimeError(f"{mod} imported from outside this checkout")
    print("Synthetic checks passed. Archive and replay checks are separate.")


if __name__ == "__main__":
    verify()

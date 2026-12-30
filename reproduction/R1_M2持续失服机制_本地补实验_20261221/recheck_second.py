"""Rebuild retest/checked on a copy without running solvers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from second import check,R,read
if __name__=='__main__':
    (R/'checked').mkdir(exist_ok=True)
    for row in read(R/'design.json')['cases']:
        print(check(row),flush=True)

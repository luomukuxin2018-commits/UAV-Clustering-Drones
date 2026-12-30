"""Re-evaluate frozen R1 release decisions and scores on the original graphs."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import KNOWN, R1, ROOT, now, read, write, load_short
from p1_common import R, part, psutil
from strict_gate import StrictGate


def check_one(entry):
    unit, c, _, groups, heads, graphs = load_short(entry)
    tr = graphs['short']
    folder = R1/'raw'/'short'/unit
    results = []
    for arm in ('TRrs', 'LRc'):
        data = read(folder/(arm+'_strict.json.gz'))
        counts = Counter()
        gate = StrictGate(tr.N)
        for event in data['installs']:
            t = event['t']
            check = R.Checker(tr.adjacency(t), *c)
            prior = dict(part(data['frames'][t-2]) if t>1 else part(zip(groups, heads)))
            old, new = part(event['old']), part(event['candidate'])
            before = tuple((g, h) for g, h in old if g in prior)
            free = set(event['free'])
            proposed = tuple((g, h) for g, h in new if len(g) != 1 or h not in free)
            old_real, new_real = set(dict(before)), set(dict(proposed))
            if any((g in old_real) != (g in new_real) for g in dict(old).keys() & dict(new).keys()):
                counts['r1_role_ambiguities'] += 1
                continue
            nodes = {v for g, _ in old for v in g}
            result, status, _ = gate.resolve_real(check, t, event['kind'], event['launch'], before,
                                                    proposed, event['task'], nodes, tr.keys[t])
            expected = tuple((g, h) for g, h in part(event['output']) if g in old_real or g in new_real)
            assert result == expected and status == event['outcome'], (unit, arm, t, result, expected)
            baseline = event['decisions']
            updated = gate.events[-1]['decisions']
            assert len(baseline) == len(updated)
            for x, y in zip(baseline, updated, strict=True):
                assert all(x[key] == y[key] for key in ('leader', 'score_old', 'score_new', 'accepted'))
            counts['matched_decisions'] += len(baseline)
            counts['matched_releases'] += 1
        check_scores = [gate.coverage(R.Checker(tr.adjacency(t), *c), part(frame))
                        for t, frame in enumerate(data['frames'], 1)]
        assert check_scores == data['served']
        results.append(dict(unit=unit, arm=arm, matched_scores=len(check_scores), **counts))
    return results


if __name__ == '__main__':
    psutil.Process().cpu_affinity([13])
    source = read(R1/'design.json')
    entries = {e['unit']: e for e in source['entries'] if e['batch'] == 'short'}
    selected = {}
    for e in sorted(entries.values(), key=lambda e: e['index']):
        selected.setdefault((e['motion'], e['N']), e)
    selected[('M2', 400)] = entries[KNOWN]
    assertions = [r for e in selected.values() for r in check_one(e)]
    write(ROOT/'diagnostics'/'r1_compatibility.json', dict(completed=now(), rows=assertions))
    print(f"Matched {sum(r.get('matched_releases', 0) for r in assertions)} releases and "
          f"{sum(r['matched_scores'] for r in assertions)} score frames in {len(assertions)} runs", flush=True)

"""Read back committed archives and reconstruct the saved controller memberships."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import ROOT, hashbytes, inspect_commit, now, np, part, psutil, read, write


def membership(arm, state, n):
    if arm == 'Vs':
        forest = []
        for h, role in enumerate(state['state']):
            if role in ('CH', 'ISO-CH'):
                descendants, pending = [], [h]
                assert state['parent'][h] == -1
                while pending:
                    v = pending.pop()
                    assert v not in descendants
                    descendants.append(v)
                    children = state['children'][v]
                    assert all(state['parent'][w] == v for w in children)
                    pending.extend(children)
                forest.append((descendants, h))
        return part(forest)
    if arm == 'LRc':
        return part((g, h) for _, g, h in state['cl'])
    if arm == 'O1s':
        groups = [(group, int(head)) for head, group in state['cl'].items()]
        off = state['pending']
    elif arm == 'O2s':
        groups = [(cluster['members'], cluster['head']) for cluster in state['cl'].values()]
        off = state['off']
    else:
        assigned = {int(h): [int(h)] for h in state['ch']}
        for v, h in state['cm'].items():
            assigned[h].append(int(v))
        groups = [(g, h) for h, g in assigned.items()]
        off = state['off']
    assert sorted(list(off) + [v for g, _ in groups for v in g]) == list(range(n))
    return part(groups)


def check_one(raw, keys):
    arm, n, frames = raw['arm'], raw['case']['N'], raw['frames']
    calls = {call['id']: call for call in raw['calls']}
    assert len(calls) == len(raw['launches'])
    count = Counter(launches=len(calls), frames=len(frames))
    for event in raw['launches']:
        call = calls[event['task']]
        t = event['t']
        assert call['t_launch'] == t and keys[t] == event['graph_sha256'] == call['launch_graph_sha256']
        if call['resolved_at'] is not None:
            assert keys[call['resolved_at']] == call['release_graph_sha256']
        if arm == 'TRrs':
            scope = part((g, h) for _, g, h, placeholder, _ in event['state'] if not placeholder)
            assert set(scope) <= set(part(frames[t-1]))
        else:
            assert membership(arm, event['state'], n) == part(event['frame']) == part(frames[t-1])
            assert membership(arm, call['state_proposed'], n) == part(call['proposal'])
    checks = raw['installs'] if arm == 'TRrs' else raw['installs']+raw['head_refresh']
    for event in checks:
        assert keys[event['t']] == event['graph_sha256']
        if arm == 'TRrs':
            actual = part((g, h) for _, g, h, placeholder, _ in event['state_after'] if not placeholder)
        else:
            actual = membership(arm, event['state_after'], n)
        assert actual == part(event['output'])
        count['feedback_snapshots'] += 1
    for e in raw['installs']:
        count['components'] += len(e['decisions'])
        for c in e['decisions']:
            if c['accepted']:
                assert c['score_new'] >= c['score_old'] and not c['invalid']
        if e['outcome'] in ('rejected', 'partial'):
            count[e['outcome']] += 1
    return count


def run(phase):
    dest = ROOT/'formal'
    entries = read(dest/'design.json')
    picked = [e for e in entries if phase == 'all' or e['batch'] == phase]
    hashes = {}
    counts = Counter()
    by_arm = {}
    for e in picked:
        data = inspect_commit(dest, e)
        assert data is not None, e['unit']
        graph = dest/data['graph']
        if graph not in hashes:
            with np.load(graph, allow_pickle=False) as archive:
                hashes[graph] = archive['graph_sha256'].tolist()
                assert archive['trace_sha256'] == e['trace_sha256'] and archive['n'] == e['N']
                assert [hashbytes(row) for row in archive['adjacency']] == hashes[graph]
        for arm, item in data['arms'].items():
            raw = read(dest/item['path'])
            assert raw['case'] == e and raw['arm'] == arm and raw['cpu'] == data['cpu']
            assert raw['scores'] == item['scores'] and raw['timings'] == item['timings']
            result = check_one(raw, hashes[graph])
            by_arm.setdefault(arm, Counter()).update(result)
            counts.update(result)
    report = dict(phase=phase, cases=len(picked), graph_series=len(hashes), checks=dict(counts),
                  by_arm={arm: dict(vals) for arm, vals in by_arm.items()}, completed=now())
    write(dest/f'archive_integrity_{phase}.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('short', 'all'))
    args = p.parse_args()
    psutil.Process().cpu_affinity([13])
    run(args.phase)

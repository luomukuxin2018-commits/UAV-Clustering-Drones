"""Q47 C7. Read recorded runs only. No trajectory loading."""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from q41lib import CONFIG, jload, jdump


def check_queue(result, calls, ticks):
    rebuild = [c for c in calls if c['kind'] == 'rebuild']
    local = [c for c in calls if c['kind'] == 'local']
    threshold = result['trig']; k = 0
    launches = {c['t_launch']: c for c in rebuild}
    assert len(launches) == len(rebuild)
    for tick in ticks:
        t = tick['t']
        active_before = [c for c in rebuild if c['t_launch'] < t < c['t_release']]
        assert len(active_before) <= 1
        k = k + 1 if threshold is not None and not active_before and tick['available_nodes'] / result['N'] < threshold['frac'] else 0
        assert tick['k'] == k
        if t in launches:
            assert k == threshold['ticks']
            k = 0
        elif threshold is not None and t < ticks[-1]['t']:
            assert k < threshold['ticks']
        active_after = [c for c in rebuild if c['t_launch'] <= t < c['t_release']]
        assert len(active_after) <= 1 and tick['rb_inflight'] == bool(active_after)
        if active_after:
            assert tick['n_split'] == 0
            assert not any(c['t_launch'] == t for c in local)
        assert tick['n_cancelled'] == sum(c['cancelled_at'] == t for c in local)
    for c in rebuild:
        t = c['t_launch']
        assert c['t_release'] == t + max(1, math.ceil(c['v_s']))
        assert c['queue_wait'] == 0 and c['cancelled_at'] is None
        for old in local:
            if old['t_launch'] < t < old['t_release'] and (old['cancelled_at'] is None or old['cancelled_at'] >= t):
                assert old['outcome'] == 'cancelled' and old['cancelled_at'] == t
    for c in local:
        if c['outcome'] == 'cancelled':
            assert c['cancelled_at'] in launches and c['resolved_at'] is None
        else:
            assert c['cancelled_at'] is None
    assert result['triggers'] == result['rebuilds']['launched'] == len(rebuild)
    assert result['rebuilds']['installed'] == sum(c['outcome'] == 'installed' for c in rebuild)
    assert result['rebuilds']['censored'] == sum(c['outcome'] == 'censored' for c in rebuild)
    for event, c in zip(result['rb_log'], rebuild):
        assert event['t_launch'] == c['t_launch'] and event['t_install'] == c['resolved_at']
        if event['next_trigger'] is not None:
            assert event['next_trigger'] - event['t_install'] >= threshold['ticks'] - 1
    return dict(passed=True, rebuilds=len(rebuild), cancelled=sum(c['outcome'] == 'cancelled' for c in local))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('raw')
    args = ap.parse_args(); raw = Path(args.raw)
    out = []
    for p in sorted(raw.glob('*/*/committed.json')):
        d = p.parent; r = jload(d / 'result.json')
        if r['arm'] not in ('TR', 'TR0', 'TRF'): continue
        out.append(dict(unit=r['unit'], run=d.name, **check_queue(r['controller'], jload(d / 'calls.json.gz'), jload(d / 'ticks.json.gz')['controller'])))
    assert out
    jdump(raw / 'trigger_check.json', dict(passed=True, runs=out))
    print('C7 passed', len(out))


if __name__ == '__main__': main()

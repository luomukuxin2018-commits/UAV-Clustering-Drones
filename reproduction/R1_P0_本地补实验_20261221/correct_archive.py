"""Rebuild the historical task fields without altering the frozen archive."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, OLD, csv, read, table, write


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    # Only reconstruct the archived timing details. The paper tables are verified separately.
    fixed = []
    errors = []
    for original in load_csv(OLD / 'local_units.csv'):
        row = dict(original)
        arm = row['arm']
        guard = arm.startswith('guard_')
        filename = arm.removeprefix('guard_') + '.json'
        raw = read(OLD / ('gate' if guard else 'dynamic') / row['unit'] / filename)
        before_n, before_s = row.pop('n_steps'), row.pop('max_step_s')
        base = dict(maintenance_steps=None, max_maintenance_step_s=None,
                    async_tasks_launched=None, async_task_records=None, max_async_task_clock_s=None,
                    async_solver_wall_total_s=None, async_task_details='not_applicable')
        if guard or arm in ('LRc', 'LRgate', 'O1s', 'O2s', 'O3s', 'Vs'):
            maintenance = raw['events'] if guard else raw['steps']
            assert len(maintenance) == int(before_n)
            base.update(maintenance_steps=len(maintenance),
                        max_maintenance_step_s=max((x[1] for x in maintenance), default=None))
        else:
            records = raw['steps']
            launched = raw['stats']['launched']
            assert not int(before_n) and float(before_s) == 0
            assert len(records) == (0 if arm == 'Rp10' else launched)
            errors.append((arm, launched))
            base.update(async_tasks_launched=launched, async_task_records=len(records),
                        max_async_task_clock_s=max((x['v_s'] for x in records), default=None),
                        async_solver_wall_total_s=raw['stats']['solver_s'],
                        async_task_details=('unavailable' if launched > len(records) else 'complete'))
        fixed.append(dict(row, **base))
    assert len(fixed) == 510 and len(errors) == 180 and sum(n for _, n in errors) == 7866
    table(OUT / 'local_units_corrected.csv', fixed)
    missing = []
    for path in sorted(OLD.glob('**/*Rp10.json')):
        j = read(path)
        assert j['arm'] == 'Rp10' and j['steps'] == []
        missing.append(dict(file=str(path.relative_to(OLD)), unit=j['unit'],
                            tasks_launched=j['stats']['launched'],
                            aggregate_solver_wall_s=j['stats']['solver_s'],
                            max_task_s=None, timing_details='unavailable'))
    assert len(missing) == 48 and sum(x['tasks_launched'] for x in missing) == 1861
    table(OUT / 'historical_rp10_missing.csv', missing)


if __name__ == '__main__':
    main()

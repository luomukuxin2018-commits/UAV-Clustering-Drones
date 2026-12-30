"""Paired R2 results and trajectory-stratified bootstrap summaries."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import ARMS, KNOWN, ROOT, inspect_commit, inputs, np, read, write


MEASURES = ('served_pct', 'migration_per_transition', 'solver_wall_s', 'rejected_part_pct',
            'unassigned_pct', 'incumbent_illegal_pct', 'native_served_pct', 'native_migration_per_transition')
COUNT_FIELDS = ('accepted_parts', 'rejected_parts', 'changed_parts', 'tasks', 'slow_tasks',
                'illegal_installations', 'incumbent_illegal_clusters', 'incumbent_illegal_uav_ticks',
                'unassigned_uav_ticks', 'served_uav_ticks', 'evaluated_uav_ticks', 'migration', 'moved',
                'joined', 'left', 'head_changes', 'transitions')
CALL_OUTCOMES = ('installed', 'partial', 'rejected', 'noop', 'failed', 'cancelled', 'censored')
SIZES = (100, 200, 400)
REPLICATES = 10000
SEED = 6261221


def csv_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def historic(unit, arm):
    path = inputs.RAW / unit / (arm+'W_r1') / 'result.json'
    data = read(path)
    assert data['unit'] == unit and data['arm'] == arm and data['t_first'] == 1 and data['t_last'] == 300
    return data, str(path.relative_to(ROOT.parent))


def case_rows(entries, dest):
    rows, case_meta = [], {}
    for entry in entries:
        data = inspect_commit(dest, entry)
        if data is None:
            raise RuntimeError(f"Missing complete case {entry['unit']}")
        unit = entry['unit']
        case_meta[unit] = data
        for arm, item in data['arms'].items():
            scores, timings = item['scores'], item['timings']
            native, native_path = historic(unit, arm)
            assert native['trace_sha256'] == entry['trace_sha256']
            assert native['start']['partition_sha256'] == entry['start_sha256']
            assert scores['evaluated_uav_ticks'] == 300*entry['N'] and scores['transitions'] == 299
            count = {key: scores[key] for key in COUNT_FIELDS}
            denom = count['evaluated_uav_ticks']
            native_count = round(native['summary']['A_node']*denom)
            native_migration = round(native['summary']['changed_per_tick']*299)
            assert abs(native_count/denom - native['summary']['A_node']) < 1e-12
            assert abs(native_migration/299 - native['summary']['changed_per_tick']) < 1e-12
            changed = count['changed_parts']
            tags = {k: entry[k] for k in ('unit', 'trace', 'batch', 'motion', 'N', 'family', 'degree', 'block',
                                        'initial_covered', 'trace_sha256', 'start_sha256')}
            c = entry['constraint']
            rows.append(dict(**tags, L=c[0], U=c[1], H=c[2], arm=arm, cpu=data['cpu'],
                             position=data['order'].index(arm), **count, **timings,
                             **{f'calls_{k}': scores['call_outcomes'].get(k, 0) for k in CALL_OUTCOMES},
                             rejected_part_pct=100*count['rejected_parts']/changed if changed else 0.,
                             served_pct=100*count['served_uav_ticks']/denom,
                             migration_per_transition=count['migration']/299,
                             unassigned_pct=100*count['unassigned_uav_ticks']/denom,
                             incumbent_illegal_pct=100*count['incumbent_illegal_uav_ticks']/denom,
                             native_served_pct=100*native_count/denom,
                             native_migration_per_transition=native_migration/299,
                             native_served_uav_ticks=native_count, native_migration=native_migration,
                             historic_server_wall_s=native['wall_s'], raw_bytes=item['bytes'],
                             raw_path=item['path'], raw_sha256=item['sha256'], native_path=native_path))
    return rows, case_meta


def sign(value):
    return int(value > 0) - int(value < 0)


def paired_rows(rows):
    cases = defaultdict(dict)
    for row in rows:
        cases[row['unit']][row['arm']] = row
    paired = []
    for unit, methods in cases.items():
        assert set(methods) == set(ARMS)
        tr = methods['TRrs']
        for other in ARMS:
            if other == 'TRrs':
                continue
            control = methods[other]
            served = tr['served_uav_ticks'] - control['served_uav_ticks']
            moved = tr['migration'] - control['migration']
            old_served = tr['native_served_uav_ticks'] - control['native_served_uav_ticks']
            old_moved = tr['native_migration'] - control['native_migration']
            paired.append(dict(unit=unit, trace=tr['trace'], batch=tr['batch'], motion=tr['motion'], N=tr['N'],
                               L=tr['L'], U=tr['U'], H=tr['H'], control=other,
                               served_diff_pp=100*served/tr['evaluated_uav_ticks'], served_uav_ticks_diff=served,
                               migration_diff_per_transition=moved/299, migration_diff=moved,
                               solver_wall_s_diff=tr['solver_wall_s']-control['solver_wall_s'],
                               native_served_diff_pp=100*old_served/tr['evaluated_uav_ticks'],
                               native_migration_diff_per_transition=old_moved/299,
                               served_reversal=sign(served)*sign(old_served) < 0,
                               migration_reversal=sign(moved)*sign(old_moved) < 0,
                               tr_raw=tr['raw_path'], control_raw=control['raw_path']))
    return paired


def estimates(rows, paired):
    by_trajectory = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_trajectory[(row['motion'], row['N'])][row['trace']].append(row)
    rng = np.random.default_rng(SEED)
    summary, deltas, rank_rows = [], [], []
    for model in ('M1', 'M2'):
        point, boot = {}, {}
        for n in SIZES:
            trajectories = by_trajectory[model, n]
            arrays = []
            for trace_id in sorted(trajectories):
                tray = trajectories[trace_id]
                arrays.append([[np.mean([r[k] for r in tray if r['arm'] == arm]) for k in MEASURES]
                               for arm in ARMS])
            matrix = np.asarray(arrays, dtype=float)
            point[n] = matrix.mean(axis=0)
            index = rng.integers(len(matrix), size=(REPLICATES, len(matrix)))
            boot[n] = matrix[index].mean(axis=1)
        point['all'] = np.mean([point[n] for n in SIZES], axis=0)
        boot['all'] = np.mean([boot[n] for n in SIZES], axis=0)
        for n in ('all', *SIZES):
            model_rows = [r for r in rows if r['motion'] == model and (n == 'all' or r['N'] == n)]
            p = point[n]
            for i, arm in enumerate(ARMS):
                subset = [r for r in model_rows if r['arm'] == arm]
                traces = defaultdict(list)
                for row in subset:
                    traces[row['trace']].append(row['served_pct'])
                arithmetic = {k: float(p[i, j]) for j, k in enumerate(MEASURES)}
                inline = {k: sum(r[k] for r in subset) for k in (*COUNT_FIELDS, *(f'calls_{k}' for k in CALL_OUTCOMES))}
                unit_count = len(subset)
                summary.append(dict(motion=model, N=n, arm=arm, units=unit_count, trajectories=len(traces),
                                    **arithmetic, **inline,
                                    served_pct_trajectory_equal=float(np.mean([np.mean(c) for c in traces.values()])),
                                    served_pct_uav_time_weighted=100*inline['served_uav_ticks']/inline['evaluated_uav_ticks'],
                                    reject_pct_all_changed_components=(100*inline['rejected_parts']/inline['changed_parts']
                                                                       if inline['changed_parts'] else 0.),
                                    total_solver_wall_s=sum(r['solver_wall_s'] for r in subset),
                                    total_solver_cpu_s=sum(r['solver_cpu_s'] for r in subset),
                                    total_elapsed_wall_s=sum(r['elapsed_wall_s'] for r in subset)))
            for metric_index, historic_index, descending in ((0, 6, True), (1, 7, False)):
                strict = sorted(range(len(ARMS)), key=lambda i: (-p[i, metric_index] if descending else p[i, metric_index], ARMS[i]))
                native = sorted(range(len(ARMS)), key=lambda i: (-p[i, historic_index] if descending else p[i, historic_index], ARMS[i]))
                for i, arm in enumerate(ARMS):
                    strict_rank = 1+sum(sign(p[j, metric_index]-p[i, metric_index]) == (1 if descending else -1)
                                        for j in strict)
                    native_rank = 1+sum(sign(p[j, historic_index]-p[i, historic_index]) == (1 if descending else -1)
                                        for j in native)
                    rank_rows.append(dict(motion=model, N=n, metric=MEASURES[metric_index], arm=arm,
                                          strict_value=float(p[i, metric_index]), strict_rank=strict_rank,
                                          native_value=float(p[i, historic_index]), native_rank=native_rank,
                                          rank_change=native_rank-strict_rank))
            tr_i = ARMS.index('TRrs')
            for i, arm in enumerate(ARMS):
                if arm == 'TRrs':
                    continue
                subset = [r for r in paired if r['motion'] == model and r['control'] == arm and
                          (n == 'all' or r['N'] == n)]
                vals = dict(motion=model, N=n, control=arm, units=len(subset),
                            trajectories=len({r['trace'] for r in subset}))
                for j, metric in enumerate(('served_diff_pp', 'migration_diff_per_transition')):
                    sample = boot[n][:, tr_i, j] - boot[n][:, i, j]
                    low, high = np.percentile(sample, [2.5, 97.5])
                    old_index = 6+j
                    strict_delta = p[tr_i, j]-p[i, j]
                    old_delta = p[tr_i, old_index]-p[i, old_index]
                    vals.update({metric: float(strict_delta), metric+'_low95': float(low), metric+'_high95': float(high),
                                 'native_'+metric: float(old_delta), metric+'_rank_reversal': sign(strict_delta)*sign(old_delta)<0})
                for name, col, wins in (('served', 'served_uav_ticks_diff', 1), ('migration', 'migration_diff', -1)):
                    signs = Counter(sign(r[col]) for r in subset)
                    vals.update({name+'_wins': signs[wins], name+'_ties': signs[0], name+'_losses': signs[-wins],
                                 name+'_unit_reversals': sum(r[name+'_reversal'] for r in subset)})
                vals['solver_wall_s_diff'] = float(p[tr_i, 2]-p[i, 2])
                deltas.append(vals)
    return summary, deltas, rank_rows


def continuation_cost(entries, case_meta, rows, phase_status):
    rows_by_size = defaultdict(list)
    waiting_by_size = Counter((e['motion'], e['N']) for e in entries if e['batch'] == 'remaining')
    for data in case_meta.values():
        rows_by_size[data['case']['motion'], data['case']['N']].append(data)
    total = dict(estimated_remaining_core_s=0., estimated_remaining_raw_bytes=0.,
                 observed_first_batch_core_s=0.)
    detail = []
    for (motion, n), complete in sorted(rows_by_size.items()):
        size = len(complete)
        units = waiting_by_size[motion, n]
        time = sum(c['total_wall_s'] for c in complete)
        byte_count = sum(item['bytes'] for c in complete for item in c['arms'].values())
        estimate = time*units/size
        est_bytes = byte_count*units/size
        total['estimated_remaining_core_s'] += estimate
        total['estimated_remaining_raw_bytes'] += est_bytes
        total['observed_first_batch_core_s'] += time
        detail.append(dict(motion=motion, N=n, first_batch_cases=size, remaining_cases=units,
                           observed_core_s=time, observed_raw_bytes=byte_count, estimated_remaining_core_s=estimate,
                           estimated_remaining_raw_bytes=est_bytes))
    total['observed_first_batch_elapsed_s'] = phase_status['elapsed_s']
    effective_cores = total['observed_first_batch_core_s']/phase_status['elapsed_s']
    total['observed_effective_cores'] = effective_cores
    total['estimated_remaining_elapsed_s'] = total['estimated_remaining_core_s']/effective_cores
    total['estimated_remaining_balanced_elapsed_s'] = total['estimated_remaining_core_s']/12
    total['historic_trrs_server_wall_s_first_batch'] = sum(r['historic_server_wall_s'] for r in rows if r['arm'] == 'TRrs')
    return detail, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('short', 'all'))
    phase = parser.parse_args().phase
    dest = ROOT/'formal'
    source = read(dest/'design.json')
    if phase == 'all':
        assert (dest/'complete_remaining.json').exists()
    entries = [e for e in source if phase == 'all' or e['batch'] == 'short']
    first_batch_status = read(dest/'complete_short.json')
    rows, case_meta = case_rows(entries, dest)
    assert len(rows) == (360 if phase == 'short' else 3132)
    assert sum(row['illegal_installations'] for row in rows) == 0
    assert all(row['initial_covered'] == 386 and row['unassigned_uav_ticks'] >= 14
               for row in rows if row['unit'] == KNOWN)
    paired = paired_rows(rows)
    assert len(paired) == len(entries)*5
    summary, deltas, ranks = estimates(rows, paired)
    report = dest/'tables'/phase
    report.mkdir(parents=True, exist_ok=True)
    csv_rows(report/'unit_methods.csv', rows)
    csv_rows(report/'unit_paired_differences.csv', paired)
    csv_rows(report/'motion_size_results.csv', summary)
    csv_rows(report/'motion_size_paired_bootstrap.csv', deltas)
    csv_rows(report/'native_strict_rank_comparison.csv', ranks)
    if phase == 'short':
        detail, cost = continuation_cost(source, case_meta, rows, first_batch_status)
        csv_rows(report/'continuation_cost_by_stratum.csv', detail)
        write(report/'continuation_cost.json', cost)
    else:
        for row in summary:
            if row['N'] == 'all':
                assert row['evaluated_uav_ticks'] == 17820000
                assert row['units'] == 261 and row['trajectories'] == 87
    write(report/'metadata.json', dict(phase=phase, cases=len(entries), runs=len(rows),
                                      trajectory_bootstrap=dict(seed=SEED, replicates=REPLICATES,
                                                                sample_unit='trajectory',
                                                                strata=['motion', 'N'], percentiles=[2.5, 97.5],
                                                                interval='pointwise'),
                                      primary='mean across constraints; then mean trajectories; then equal sizes',
                                      rejection='rejected changed components / all changed components',
                                      unit_rejection_when_no_changed_components=0,
                                      migration='max-overlap matching; includes joins/leaves; excludes pure reheading',
                                      native='archived Q64 deployment; historic compute times not compared',
                                      empirical_timing='native wall time; includes cancelled and censored solves'))
    print(f'{phase}: {len(entries)} cases, {len(rows)} arms, {len(paired)} pairs, {report}', flush=True)


if __name__ == '__main__':
    main()
